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

from delegate.config import Config, Limits, RouteConfig, Target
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


def test_a_full_access_only_worker_needs_a_pinned_mode() -> None:
    request = DelegateRequest(brief="b", title="t", cwd=Path())
    target = Target(name="pa", harness="pa", model="m")
    caps = full_access_only()
    refused = resolve_modes(request, target, ("auto", "default"), Limits(), caps)
    assert refused == Refusal(
        kind="permissions_unsupported", fields={"permissions": "auto", "supported": "full-access"}
    )
    pinned = replace(target, permissions="full-access")
    assert resolve_modes(
        request, pinned, ("auto", "default"), Limits(max_permissions="full-access"), caps
    ) == (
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


@pytest.mark.parametrize("explicit_config", [False, True])
@pytest.mark.slow
def test_dg_route_starts_one_translator_that_maps_names_and_stops_it(
    world: World, explicit_config: bool
) -> None:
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
    config_args = ("--config-dir", env.pop("DG_CONFIG_DIR")) if explicit_config else ()

    def command(*args: str) -> dict:
        return dg(env, *config_args, *args)

    try:
        started = command("route", "start", "gt")
        assert started["ok"] and started["pid"] and started["port"]
        assert command("route", "start", "gt")["pid"] == started["pid"]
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
        stopped = command("route", "stop", "gt")
        server.shutdown()
    assert stopped == {"ok": True, "route": "gt", "stopped": True}
    assert command("route", "stop", "gt")["stopped"] is False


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


def test_translator_forwards_thinking_level_and_budgets_as_reasoning_effort() -> None:
    high = openai_request(
        "upstream-x",
        {
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "XHIGH"}},
        },
        stream=False,
    )
    assert high["reasoning_effort"] == "xhigh"
    off = openai_request(
        "upstream-x",
        {
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "generationConfig": {"thinkingConfig": {"thinkingBudget": 0}},
        },
        stream=False,
    )
    assert off["reasoning_effort"] == "none"
    dynamic = openai_request(
        "upstream-x",
        {
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "generationConfig": {"thinkingConfig": {"thinkingBudget": -2}},
        },
        stream=False,
    )
    assert "reasoning_effort" not in dynamic


def test_route_health_can_run_inside_an_event_loop() -> None:
    from delegate.delegate import route_up
    from delegate.routes.native import NativeRoute

    async def run() -> None:
        assert await route_up(NativeRoute())

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["native", "direct", "failed"])
def test_route_start_refuses_when_nothing_starts(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from delegate import registry
    from delegate.cli import route_command
    from delegate.routes.native import DirectRoute, NativeRoute

    def fail() -> None:
        raise RouteDown("r")

    route = (
        NativeRoute() if kind == "native" else DirectRoute(RouteConfig(name="r", kind="direct"), {})
    )
    if kind == "failed":
        monkeypatch.setattr(route, "start", fail)
    monkeypatch.setattr(registry, "routes", lambda *_: {"r": route})
    outcome = route_command(
        SimpleNamespace(name="r", action="start"), SimpleNamespace(config=Config(), environ={})
    )
    assert isinstance(outcome, Refusal)
    assert outcome.kind == ("route_down" if kind == "failed" else "bad_arguments")


def test_header_value_changes_invalidate_the_route_fingerprint() -> None:
    from delegate.routes.gemini_translator import fingerprint

    config = RouteConfig(name="r", kind=KIND, headers={"X-Team": "one"})
    assert fingerprint(config) != fingerprint(replace(config, headers={"X-Team": "two"}))


def test_stop_escalates_and_keeps_the_record_when_the_process_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import signal

    from delegate.routes import gemini_translator as gt

    route = GeminiTranslatorRoute(RouteConfig(name="r", kind=KIND), tmp_path)
    route.folder.mkdir()
    record = gt.Record(pid=123, port=1234, fingerprint="f")
    route.record_path.write_text(json.dumps({"pid": 123, "port": 1234, "fingerprint": "f"}))
    monkeypatch.setattr(route, "running", lambda: record)
    monkeypatch.setattr(gt, "read_health", lambda _: {"pid": 123, "route": "r"})
    monkeypatch.setattr(gt, "STOP_TIMEOUT_S", 0.001)
    from types import SimpleNamespace

    import psutil

    sent = []

    def wait(timeout: float) -> None:
        raise psutil.TimeoutExpired(timeout)

    process = SimpleNamespace(send_signal=lambda sig: sent.append((123, sig)), wait=wait)
    monkeypatch.setattr(psutil, "Process", lambda _: process)
    assert route.stop() is False
    assert (123, signal.SIGTERM) in sent and (123, signal.SIGKILL) in sent
    assert route.record_path.exists()


@pytest.mark.parametrize("body", [b"{", b"[]", b'{"contents": null}'])
def test_translator_returns_gemini_errors_for_malformed_input(world: World, body: bytes) -> None:
    add_config(world, TRANSLATED)
    env = {**world.env, "EXAMPLE_API_KEY": CANARY}
    started = dg(env, "route", "start", "gt")
    assert started["ok"]
    try:
        key = (Path(env["DG_STATE_DIR"]) / "routes/gt.key").read_text().strip()
        url = f"{ORIGIN}:{started['port']}/v1beta/models/gemini-x:generateContent"
        request = urllib.request.Request(url, data=body, headers={"x-goog-api-key": key})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=5)
        assert error.value.code == 400
        assert json.load(error.value)["error"]["status"] == "INVALID_ARGUMENT"
    finally:
        dg(env, "route", "stop", "gt")


def test_concurrent_starts_return_one_translator(world: World) -> None:
    from concurrent.futures import ThreadPoolExecutor

    add_config(world, TRANSLATED)
    env = {**world.env, "EXAMPLE_API_KEY": CANARY}
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            started = list(pool.map(lambda _: dg(env, "route", "start", "gt"), range(4)))
        assert all(result["ok"] for result in started)
        assert len({result["pid"] for result in started}) == 1
    finally:
        dg(env, "route", "stop", "gt")


@pytest.mark.parametrize(
    "stream, reply", [(False, b"{"), (False, b'{"choices": []}'), (True, b"data: {\n\n")]
)
@pytest.mark.slow
def test_malformed_upstream_is_a_gemini_502(world: World, stream: bool, reply: bytes) -> None:
    class BrokenUpstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, format: str, *args: object) -> None:
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), BrokenUpstream) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        add_config(
            world, TRANSLATED.replace("http://127.0.0.1:9", f"{ORIGIN}:{server.server_port}")
        )
        env = {**world.env, "EXAMPLE_API_KEY": CANARY}
        started = dg(env, "route", "start", "gt")
        assert started["ok"]
        try:
            key = (Path(env["DG_STATE_DIR"]) / "routes/gt.key").read_text().strip()
            method = "streamGenerateContent" if stream else "generateContent"
            request = urllib.request.Request(
                f"{ORIGIN}:{started['port']}/v1beta/models/gemini-x:{method}",
                data=b"{}",
                headers={"x-goog-api-key": key},
            )
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=5)
            assert error.value.code == 502
            assert json.load(error.value)["error"]["status"] == "UNAVAILABLE"
        finally:
            dg(env, "route", "stop", "gt")
            server.shutdown()


def test_stop_waits_for_the_process_even_when_health_disappears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.routes import gemini_translator as gt

    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
            'print("ready",flush=True); time.sleep(60)',
        ],
        stdout=subprocess.PIPE,
    )
    assert process.stdout is not None and process.stdout.readline() == b"ready\n"
    route = GeminiTranslatorRoute(RouteConfig(name="r", kind=KIND), tmp_path)
    record = gt.Record(pid=process.pid, port=1234, fingerprint="f")
    monkeypatch.setattr(route, "running", lambda: record)
    monkeypatch.setattr(gt, "read_health", lambda _: None)
    monkeypatch.setattr(gt, "STOP_TIMEOUT_S", 0.1)
    try:
        assert route.stop()
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


def test_start_serializes_process_creation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from delegate.routes import gemini_translator as gt

    route = GeminiTranslatorRoute(RouteConfig(name="r", kind=KIND), tmp_path)
    spawned = []

    def spawn(*args: object, **kwargs: object) -> SimpleNamespace:
        spawned.append(123)
        time.sleep(0.05)
        return SimpleNamespace(pid=123, poll=lambda: None)

    monkeypatch.setattr(gt.subprocess, "Popen", spawn)
    monkeypatch.setattr(gt, "read_health", lambda _: {"pid": 123, "route": "r"})
    monkeypatch.setattr(gt, "free", lambda _: True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: route.start(), range(2)))
    assert [result.pid for result in results] == [123, 123]
    assert spawned == [123]


def test_state_readers_never_observe_partial_record_or_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from types import SimpleNamespace

    from delegate.routes import gemini_translator as gt

    route = GeminiTranslatorRoute(RouteConfig(name="r", kind=KIND), tmp_path)
    route.folder.mkdir()
    before = json.dumps({"pid": 1, "port": 1, "fingerprint": "old"})
    route.record_path.write_text(before)
    observed = []
    original_open, original_replace = os.open, os.replace

    def observe(path: Path) -> None:
        if path in (route.record_path, route.key_path) and path.exists():
            observed.append((path, path.read_text()))

    def opening(path: str, flags: int, mode: int = 0o777, **kwargs: object) -> int:
        fd = original_open(path, flags, mode, **kwargs)
        observe(Path(path))
        return fd

    def replacing(source: str, destination: str) -> None:
        observe(Path(destination))
        original_replace(source, destination)

    monkeypatch.setattr(os, "open", opening)
    monkeypatch.setattr(os, "replace", replacing)
    monkeypatch.setattr(route, "running", lambda: None)
    monkeypatch.setattr(
        gt.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=123, poll=lambda: None)
    )
    monkeypatch.setattr(gt, "read_health", lambda _: {"pid": 123, "route": "r"})
    monkeypatch.setattr(gt, "free", lambda _: True)
    assert route.start().pid == 123
    assert observed
    assert all(bool(contents) for _, contents in observed)
    assert all(
        json.loads(contents)["pid"] in (1, 123)
        for path, contents in observed
        if path == route.record_path
    )
    assert route.key_path.stat().st_mode & 0o077 == 0
    assert route.record_path.stat().st_mode & 0o077 == 0
    assert json.loads(route.record_path.read_text())["schema_version"] == 1


def test_server_instances_keep_their_own_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from delegate.routes import gemini_translator as gt

    configs = {
        name: RouteConfig(
            name=name, kind=KIND, upstream="http://127.0.0.1:9", key_env="EXAMPLE_API_KEY"
        )
        for name in ("one", "two")
    }
    monkeypatch.setattr(gt, "load_config", lambda: SimpleNamespace(routes=configs))
    monkeypatch.setattr(
        gt, "resolve_secret", lambda _: SimpleNamespace(get_secret_value=lambda: "local")
    )
    monkeypatch.setattr(gt.signal, "signal", lambda *args: None)
    servers = []
    original = ThreadingHTTPServer.__init__
    ready = threading.Event()

    def initialized(server: ThreadingHTTPServer, *args: object, **kwargs: object) -> None:
        original(server, *args, **kwargs)
        servers.append(server)
        ready.set()

    monkeypatch.setattr(ThreadingHTTPServer, "__init__", initialized)
    threads = []
    try:
        for name in configs:
            ready.clear()
            thread = threading.Thread(target=gt.serve, args=(name, 0, tmp_path), daemon=True)
            threads.append(thread)
            thread.start()
            assert ready.wait(5)
        for server, name in zip(servers, configs, strict=True):
            with urllib.request.urlopen(
                f"{ORIGIN}:{server.server_port}/health", timeout=5
            ) as response:
                assert json.load(response)["route"] == name
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(5)


def test_serve_exits_cleanly_when_the_selected_config_has_no_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from delegate.routes import gemini_translator as gt

    monkeypatch.setattr(gt, "load_config", lambda: SimpleNamespace(routes={}))
    assert gt.serve("absent", 0, tmp_path) == 2
