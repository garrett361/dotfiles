"""Live runs of the ACP workers through dg, on a model and route named by the environment."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from delegate.harnesses.acp import passed_env
from delegate.types import Question
from tests.conftest import Orchestrator, Ran, World

MODEL = "DG_LIVE_MODEL"
PROVIDER = "DG_LIVE_PRIME_AGENT_PROVIDER"
KEY_ENV = "DG_LIVE_KEY_ENV"
TEAM_ENV = "DG_LIVE_TEAM_ENV"
UPSTREAM = "DG_LIVE_UPSTREAM"
HEADER = "DG_LIVE_HEADER"
AGY_MODEL = "DG_LIVE_AGY_MODEL"
AGY_WIRE = "DG_LIVE_AGY_WIRE"
EFFORT = "DG_LIVE_EFFORT"
DEFAULT_AGY_MODEL = "gemini-3.1-pro"
DEFAULT_AGY_WIRE = "gemini-3.1-pro-preview,gemini-3.1-flash-lite"
DEFAULT_EFFORT = "low"
TURN_S = 240.0


def needs(*names: str, binary: str) -> None:
    missing = [name for name in names if not os.environ.get(name)]
    if missing or shutil.which(binary) is None:
        pytest.skip(f"set {', '.join(missing) or binary}")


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
    world.env["DG_FAKE"] = "prime-agent"
    team = f', team_env = "${TEAM_ENV}"' if os.environ.get(TEAM_ENV) else ""
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text() + "[targets.glm]\n"
        'harness = "prime-agent"\n'
        f'model = "${MODEL}"\n'
        'mode = "full-access"\n'
        f'options = {{ provider = "${PROVIDER}", key_env = "${KEY_ENV}"{team}, '
        f'daemon_socket = "{daemon_socket}", session_dir = "{tmp_path / "pa-sessions"}" }}\n'
    )
    live = {
        name: os.environ[name]
        for name in (MODEL, PROVIDER, KEY_ENV, TEAM_ENV)
        if name in os.environ
    }
    orchestrator = world.orchestrator(
        "--mode",
        "full-access",
        env={
            **live,
            **passed_env(
                {"key_env": os.environ.get(KEY_ENV, ""), "team_env": os.environ.get(TEAM_ENV, "")}
            ),
        },
    )
    effort = os.environ.get(EFFORT, DEFAULT_EFFORT)
    first = orchestrator.delegate(
        "Reply with the single word: pong", "--effort", effort, target="glm"
    )
    task = world.settled(first, TURN_S)
    assert task.status == "completed", task
    assert "pong" in (task.result or "").lower()
    assert task.usage.turns == 1 and task.usage.input_tokens > 0

    brief = "Run the shell command `sleep 15` with your bash tool, then reply with the word DONE."
    sent = orchestrator.dg("send", first, input=brief)
    assert sent.code == 0, sent
    second = sent.json["task_id"]
    steered = steer_after_tool(world, orchestrator, second)
    assert steered is not None and steered.code == 0, steered
    assert steered.json["outcome"] == "steered"
    done = world.settled(second, TURN_S)
    assert done.status == "completed", done
    assert "STEERED" in said(world, second)

    orchestrator.kill()
    assert world.all_gone(60.0)
    listed = json.loads(daemon(daemon_socket, "list", "--all", "--json").stdout)
    native = world.store.thread(task.thread_id).native_id
    states = {entry["sessionId"]: entry["lifecycle"] for entry in listed["sessions"]}
    assert states.get(native) == "archived", states


def said(world: World, task_id: str) -> str:
    """Everything the worker said in the turns of task_id's thread since it was created."""
    task = world.task(task_id)
    events = world.store.thread_dir(task.thread_id) / "events.jsonl"
    records = [json.loads(line) for line in events.read_text().splitlines()]
    return "\n".join(
        record["text"]
        for record in records
        if record["type"] == "Message" and record["at"] >= task.created
    )


def settled_status(world: World, task_id: str, status: str) -> None:
    deadline = time.monotonic() + TURN_S
    while world.task(task_id).status != status:
        assert time.monotonic() < deadline, world.task(task_id)
        time.sleep(0.2)


def steer_after_tool(world: World, orchestrator: Orchestrator, task_id: str) -> Ran | None:
    """Steer the task once its running turn has called a tool."""
    events = world.store.thread_dir(world.task(task_id).thread_id) / "events.jsonl"
    seen = events.read_text().count('"ToolCall"')
    deadline = time.monotonic() + TURN_S
    while time.monotonic() < deadline:
        if events.read_text().count('"ToolCall"') > seen:
            return orchestrator.dg(
                "send", task_id, "--delivery", "steer", input="End with STEERED."
            )
        time.sleep(0.2)
    return None


@pytest.mark.live
def test_live_agy_through_the_translator_answers_asks_and_steers(world: World) -> None:
    needs(MODEL, UPSTREAM, KEY_ENV, binary="agy")
    world.env["DG_FAKE"] = "agy"
    wire = os.environ.get(AGY_WIRE, DEFAULT_AGY_WIRE).split(",")
    models = ", ".join(f'"{name}" = "${MODEL}"' for name in wire)
    headers = ""
    if os.environ.get(HEADER) and os.environ.get(TEAM_ENV):
        headers = f'headers = {{ "${HEADER}" = "${{{os.environ[TEAM_ENV]}}}" }}\n'
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text() + "[routes.live]\n"
        'kind = "gemini-translator"\n'
        f'upstream = "${UPSTREAM}"\n'
        f'key_env = "${KEY_ENV}"\n'
        f"{headers}"
        f"models = {{ {models} }}\n"
        "[targets.neon]\n"
        'harness = "agy"\n'
        'route = "live"\n'
        f'model = "{os.environ.get(AGY_MODEL, DEFAULT_AGY_MODEL)}"\n'
    )
    live = {
        name: os.environ[name] for name in (MODEL, UPSTREAM, KEY_ENV, HEADER) if name in os.environ
    }
    orchestrator = world.orchestrator(
        "--mode",
        "full-access",
        env={
            **live,
            **passed_env(
                {"key_env": os.environ.get(KEY_ENV, ""), "team_env": os.environ.get(TEAM_ENV, "")}
            ),
        },
    )
    down = orchestrator.dg("delegate", "neon", "--title", "t", input="Reply with: pong")
    assert down.code != 0 and down.json["error"]["kind"] == "route_down", down
    assert down.json["error"]["next"] == "dg route start live"
    started = orchestrator.dg("route", "start", "live")
    assert started.code == 0 and started.json["port"], started
    try:
        effort = os.environ.get(EFFORT, DEFAULT_EFFORT)
        first = orchestrator.delegate(
            "Reply with the single word: pong", "--effort", effort, target="neon"
        )
        task = world.settled(first, TURN_S)
        assert task.status == "completed" and "pong" in (task.result or "").lower(), task
        assert task.usage.turns == 1 and task.usage.input_tokens > 0

        question = (
            "Use your ask_question tool to ask me which color I prefer, red or blue. "
            "After I answer, reply with only my answer."
        )
        second = orchestrator.dg("send", first, input=question).json["task_id"]
        settled_status(world, second, "waiting")
        asked = world.task(second).pending[0]
        assert isinstance(asked, Question), asked
        blue = next(choice for choice in asked.choices if choice.lower() == "blue")
        answered = orchestrator.dg(
            "answer", second, "--request", asked.request_id, "--option", blue
        )
        assert answered.code == 0, answered
        done = world.settled(second, TURN_S)
        assert done.status == "completed" and "blue" in (done.result or "").lower(), done

        brief = "Run the shell command `sleep 10`, then reply with the word DONE."
        third = orchestrator.dg("send", second, input=brief).json["task_id"]
        steered = steer_after_tool(world, orchestrator, third)
        assert steered is not None and steered.json["outcome"] == "steered", steered
        finished = world.settled(third, TURN_S)
        assert finished.status == "completed", finished
        assert "STEERED" in said(world, third)
    finally:
        orchestrator.kill()
        stopped = subprocess.run(
            [sys.executable, "-m", "delegate", "route", "stop", "live", "--json"],
            env={
                **world.env,
                **live,
                **passed_env(
                    {
                        "key_env": os.environ.get(KEY_ENV, ""),
                        "team_env": os.environ.get(TEAM_ENV, ""),
                    }
                ),
            },
            capture_output=True,
            text=True,
            check=False,
        )
    assert json.loads(stopped.stdout)["stopped"] is True
    assert world.all_gone(60.0)
