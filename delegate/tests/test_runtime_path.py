import os
from pathlib import Path

import pytest
from conftest import World

from delegate import control
from delegate.control import private_socket, runtime_refusal, socket_limit
from delegate.types import ThreadId

MAX_THREAD_ID = ThreadId("0" * 16)
SOCKET_SUFFIX = 34


def runtime_of(length: int) -> str:
    return "/tmp/" + "d" * (length - len("/tmp/"))


@pytest.mark.parametrize(("platform", "limit"), [("linux", 108), ("darwin", 104)])
def test_each_platform_has_its_socket_path_limit(
    monkeypatch: pytest.MonkeyPatch, platform: str, limit: int
) -> None:
    monkeypatch.setattr(control.sys, "platform", platform)
    assert control.socket_limit() == limit


def test_a_path_at_the_limit_is_refused_and_one_below_is_allowed(tmp_path: Path) -> None:
    limit = socket_limit()
    longest = {"DG_RUNTIME_DIR": runtime_of(limit - SOCKET_SUFFIX)}
    assert len(os.fsencode(private_socket(tmp_path, MAX_THREAD_ID, longest))) == limit
    assert runtime_refusal(tmp_path, longest) is not None
    shorter = {"DG_RUNTIME_DIR": runtime_of(limit - SOCKET_SUFFIX - 1)}
    assert len(os.fsencode(private_socket(tmp_path, MAX_THREAD_ID, shorter))) == limit - 1
    assert runtime_refusal(tmp_path, shorter) is None


def test_the_refusal_names_the_length_the_limit_and_the_variable(tmp_path: Path) -> None:
    limit = socket_limit()
    environ = {"DG_RUNTIME_DIR": runtime_of(limit + 60)}
    found = runtime_refusal(tmp_path, environ)
    assert found is not None
    assert found.kind == "runtime_path"
    assert found.fields == {
        "length": str(limit + 60 + SOCKET_SUFFIX),
        "limit": str(limit),
        "runtime_dir": environ["DG_RUNTIME_DIR"],
        "folder": f"/tmp/dg-{os.getuid()}",
    }


def test_a_long_runtime_dir_is_refused_before_any_side_effect(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from test_failfast import local_cli, snapshot

    limit = socket_limit()
    world.env["DG_STATE_DIR"] = str(world.root / "absent-state")
    world.env["DG_RUNTIME_DIR"] = runtime_of(limit + 60)
    before = snapshot(world)
    code, result = local_cli(world, ("start", "fake"), monkeypatch, capsys)
    assert code == 5
    error = result["error"]
    assert error["kind"] == "runtime_path"
    assert str(limit) in error["message"]
    assert "DG_RUNTIME_DIR" in error["message"]
    assert world.env["DG_RUNTIME_DIR"] in error["message"]
    assert "/tmp" in error["next"]
    assert not (Path(world.env["DG_STATE_DIR"]) / "tasks").exists()
    assert not (Path(world.env["DG_STATE_DIR"]) / "threads").exists()
    assert snapshot(world) == before


def test_a_short_runtime_dir_still_delegates(world: World) -> None:
    owner = world.orchestrator()
    task_id = owner.delegate("@say done")
    assert world.settled(task_id).status == "completed"
