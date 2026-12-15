"""Live runs of the ACP workers through dg, on a model and route named by the environment."""

import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.conftest import World

MODEL = "DG_LIVE_MODEL"
PROVIDER = "DG_LIVE_PRIME_AGENT_PROVIDER"
KEY_ENV = "DG_LIVE_KEY_ENV"
TEAM_ENV = "DG_LIVE_TEAM_ENV"
TURN_S = 240.0


def needs(*names: str, binary: str) -> None:
    missing = [name for name in names if not os.environ.get(name)]
    if missing or shutil.which(binary) is None:
        pytest.skip(f"set {', '.join(missing) or binary}")


def passed(*refs: str) -> dict[str, str]:
    """The variables the live config names through its *_env options, for dg's environment."""
    names = [os.environ[ref] for ref in refs if os.environ.get(ref)]
    return {name: os.environ[name] for name in names if name in os.environ}


def daemon(socket: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PRIME_AGENT_DAEMON_SOCKET": str(socket)}
    return subprocess.run(
        ["prime-agent", *args], env=env, capture_output=True, text=True, timeout=60, check=False
    )


@pytest.fixture
def daemon_socket() -> Iterator[Path]:
    """A socket for a daemon of the test's own, under /tmp so its path fits a socket address."""
    folder = Path(tempfile.mkdtemp(dir="/tmp", prefix="dgpa-"))
    socket = folder / "d.sock"
    try:
        yield socket
    finally:
        daemon(socket, "shutdown", "--force")
        shutil.rmtree(folder, ignore_errors=True)


@pytest.mark.live
def test_live_prime_agent_answers_steers_and_stops_its_session(
    world: World, tmp_path: Path, daemon_socket: Path
) -> None:
    needs(MODEL, PROVIDER, KEY_ENV, binary="prime-agent")
    team = f', team_env = "${TEAM_ENV}"' if os.environ.get(TEAM_ENV) else ""
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text() + "[targets.glm]\n"
        'harness = "prime-agent"\n'
        f'model = "${MODEL}"\n'
        "ignore_mode_ceiling = true\n"
        f'options = {{ provider = "${PROVIDER}", key_env = "${KEY_ENV}"{team}, '
        f'daemon_socket = "{daemon_socket}", session_dir = "{tmp_path / "pa-sessions"}" }}\n'
    )
    live = {
        name: os.environ[name]
        for name in (MODEL, PROVIDER, KEY_ENV, TEAM_ENV)
        if name in os.environ
    }
    orchestrator = world.orchestrator(
        "--mode", "full-access", env={**live, **passed(KEY_ENV, TEAM_ENV)}
    )
    first = orchestrator.delegate("Reply with the single word: pong", target="glm")
    task = world.settled(first, TURN_S)
    assert task.status == "completed", task
    assert "pong" in (task.result or "").lower()
    assert task.usage.turns == 1 and task.usage.input_tokens > 0

    brief = "Run the shell command `sleep 15` with your bash tool, then reply with the word DONE."
    sent = orchestrator.dg("send", first, input=brief)
    assert sent.code == 0, sent
    second = sent.json["task_id"]
    steered = None
    deadline = time.monotonic() + TURN_S
    while steered is None and time.monotonic() < deadline:
        events = world.store.thread_dir(task.thread_id) / "events.jsonl"
        if '"ToolCall"' in events.read_text():
            steered = orchestrator.dg("send", second, "--mode", "steer", input="End with STEERED.")
        time.sleep(0.2)
    assert steered is not None and steered.code == 0, steered
    assert steered.json["delivery"] == "steered"
    done = world.settled(second, TURN_S)
    assert done.status == "completed", done
    assert "STEERED" in (done.result or ""), done.result

    orchestrator.kill()
    assert world.all_gone(60.0)
    listed = json.loads(daemon(daemon_socket, "list", "--all", "--json").stdout)
    native = world.store.thread(task.thread_id).native_id
    states = {entry["sessionId"]: entry["lifecycle"] for entry in listed["sessions"]}
    assert states.get(native) == "archived", states
