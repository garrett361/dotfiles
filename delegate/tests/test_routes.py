"""The routes: the per-user translator's lifecycle, its health, and refusals while it is down."""

import asyncio
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from delegate.config import Limits, RouteConfig, Target
from delegate.delegate import DelegateRequest, resolve_modes
from delegate.harnesses.base import WorkerCapabilities
from delegate.routes.base import RouteDown
from delegate.routes.gemini_translator import (
    KIND,
    ORIGIN,
    PORT_BASE,
    PORT_SPAN,
    GeminiTranslatorRoute,
    any_free_port,
    default_port,
    gemini_stream,
    openai_request,
)
from delegate.types import Refusal
from tests.conftest import World

CANARY = "-".join(("canary", "route", "key"))
TRANSLATED = (
    "[routes.gt]\n"
    'kind = "gemini-translator"\n'
    'upstream = "http://127.0.0.1:9"\n'
    'key_env = "EXAMPLE_API_KEY"\n'
    'models = { "gemini-x" = "upstream-x" }\n'
    "[targets.translated]\n"
    'harness = "fake"\n'
    'route = "gt"\n'
    'model = "scripted"\n'
)


def add_config(world: World, text: str) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(config.read_text() + text)


def test_delegating_on_a_stopped_translator_refuses_with_its_start_command(world: World) -> None:
    add_config(world, TRANSLATED)
    orchestrator = world.orchestrator("--mode", "full-access", env={"EXAMPLE_API_KEY": "k"})
    ran = orchestrator.dg("delegate", "translated", "--title", "t", input="@say hi")
    assert ran.code != 0, ran
    assert ran.json["error"]["kind"] == "route_down"
    assert ran.json["error"]["next"] == "dg route start gt"
    assert list(world.store.tasks().tasks) == []


def full_access_only() -> WorkerCapabilities:
    return WorkerCapabilities(
        can_ask_questions=False,
        can_request_approval=False,
        can_resume=False,
        modes=("full-access",),
        can_plan=False,
    )


def test_a_full_access_only_worker_needs_ignore_mode_ceiling() -> None:
    request = DelegateRequest(brief="b", title="t", cwd=Path())
    target = Target(name="pa", harness="pa", model="m")
    caps = full_access_only()
    refused = resolve_modes(request, target, ("auto", "default"), Limits(), caps)
    assert refused == Refusal(
        kind="mode_unsupported", fields={"mode": "approval-required", "supported": "full-access"}
    )
    exempt = replace(target, ignore_mode_ceiling=True)
    assert resolve_modes(request, exempt, ("auto", "default"), Limits(), caps) == (
        "full-access",
        "default",
    )


def test_each_user_gets_a_stable_port_of_their_own() -> None:
    first, second = default_port(1000, "gt"), default_port(1001, "gt")
    assert first != second
    assert default_port(1000, "gt") == first != default_port(1000, "other")
    assert all(PORT_BASE <= port < PORT_BASE + PORT_SPAN for port in (first, second))


def test_a_record_naming_a_foreign_process_is_dropped_without_signalling_it(
    tmp_path: Path,
) -> None:
    config = RouteConfig(name="gt", kind=KIND, upstream="http://127.0.0.1:9", key_env="K")
    route = GeminiTranslatorRoute(config, tmp_path)
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        route.folder.mkdir(parents=True)
        record = {"pid": stranger.pid, "port": any_free_port(), "fingerprint": "x"}
        route.record_path.write_text(json.dumps(record))
        assert route.running() is None
        with pytest.raises(RouteDown):
            asyncio.run(route.health())
        assert route.stop() is False
        assert not route.record_path.exists()
        assert stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait()


class Upstream(BaseHTTPRequestHandler):
    """A chat endpoint that streams one reply and keeps each request body it was sent."""

    seen: ClassVar[list[dict]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Upstream.seen.append({"body": body, "team": self.headers.get("X-Team")})
        chunks = [
            {"choices": [{"delta": {"content": "po"}}]},
            {"choices": [{"delta": {"content": "ng"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, format: str, *args: object) -> None:
        return


def gemini_call(port: int, model: str, key: str) -> tuple[int, str]:
    body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
    url = f"{ORIGIN}:{port}/v1beta/models/{model}:streamGenerateContent?alt=sse"
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"x-goog-api-key": key}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def dg(env: dict[str, str], *args: str) -> dict:
    ran = subprocess.run(
        [sys.executable, "-m", "delegate", *args, "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return json.loads(ran.stdout)


def test_dg_route_starts_one_translator_that_maps_names_and_stops_it(world: World) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    upstream = f"{ORIGIN}:{server.server_address[1]}/v1"
    add_config(
        world,
        "[routes.gt]\n"
        'kind = "gemini-translator"\n'
        f'upstream = "{upstream}"\n'
        'key_env = "EXAMPLE_API_KEY"\n'
        'headers = { "X-Team" = "$EXAMPLE_TEAM" }\n'
        'models = { "gemini-x" = "upstream-x" }\n',
    )
    env = {**world.env, "EXAMPLE_API_KEY": CANARY, "EXAMPLE_TEAM": "t7"}
    try:
        started = dg(env, "route", "start", "gt")
        assert started["ok"] and started["pid"] and started["port"]
        assert dg(env, "route", "start", "gt")["pid"] == started["pid"]
        state = Path(world.env["DG_STATE_DIR"]) / "routes"
        key = (state / "gt.key").read_text().strip()
        assert (state / "gt.key").stat().st_mode & 0o077 == 0
        status, text = gemini_call(started["port"], "gemini-x", key)
        assert status == 200 and '"po"' in text and '"ng"' in text
        assert '"promptTokenCount": 7' in text
        assert Upstream.seen[-1]["body"]["model"] == "upstream-x"
        assert Upstream.seen[-1]["team"] == "t7"
        assert gemini_call(started["port"], "gemini-unknown", key)[0] == 404
        assert gemini_call(started["port"], "gemini-x", "wrong")[0] == 401
        assert CANARY not in (state / "gt.log").read_text()
    finally:
        stopped = dg(env, "route", "stop", "gt")
        server.shutdown()
    assert stopped == {"ok": True, "route": "gt", "stopped": True}
    assert dg(env, "route", "stop", "gt")["stopped"] is False


def test_tool_calls_and_results_pair_up_across_the_translation() -> None:
    body = {
        "systemInstruction": {"parts": [{"text": "be brief"}]},
        "contents": [
            {"role": "user", "parts": [{"text": "list files"}]},
            {"role": "model", "parts": [{"functionCall": {"name": "ls", "args": {"d": "."}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "ls", "response": {}}}]},
        ],
        "tools": [{"functionDeclarations": [{"name": "ls", "parameters": {"type": "OBJECT"}}]}],
    }
    payload = openai_request("upstream-x", body, stream=False)
    roles = [message["role"] for message in payload["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    call = payload["messages"][2]["tool_calls"][0]
    assert payload["messages"][3]["tool_call_id"] == call["id"]
    assert payload["tools"][0]["function"]["parameters"] == {"type": "object"}
    lines = [
        b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1",'
        b' "function": {"name": "ls", "arguments": "{\\"d\\": "}}]}}]}',
        b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0,'
        b' "function": {"arguments": "\\".\\"}"}}]}, "finish_reason": "tool_calls"}]}',
        b"data: [DONE]",
    ]
    final = list(gemini_stream(lines, include_thoughts=False))[-1]
    part = final["candidates"][0]["content"]["parts"][0]
    assert part["functionCall"] == {"id": "c1", "name": "ls", "args": {"d": "."}}
    assert final["candidates"][0]["finishReason"] == "STOP"
