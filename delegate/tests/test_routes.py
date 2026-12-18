"""Proxy lifecycle and translation."""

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
from delegate.harnesses.base import WorkerCapabilities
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
from delegate.store import is_running, proc_ref
from delegate.targets import resolve_modes
from delegate.types import Refusal
from tests.conftest import World

CANARY = "-".join(("canary", "route", "key"))
TRANSLATED = (
    "[routes.gt]\n"
    'kind = "proxy"\n'
    'upstream = "http://127.0.0.1:9"\n'
    'api_key_env = "EXAMPLE_API_KEY"\n'
    'models = { "gemini-x" = "upstream-x" }\n'
)
TRANSLATED_TARGET = '[targets.translated]\nharness = "fake"\nroute = "gt"\nmodel = "scripted"\n'


def add_config(world: World, text: str) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(config.read_text() + text)


def test_workers_share_a_proxy_until_the_last_close_and_resume_it(world: World) -> None:
    from concurrent.futures import ThreadPoolExecutor

    add_config(world, TRANSLATED + TRANSLATED_TARGET)
    owners = [world.orchestrator(env={"EXAMPLE_API_KEY": CANARY}) for _ in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = list(pool.map(lambda owner: owner.delegate("@say hi", target="translated"), owners))
    state = Path(world.env["DG_STATE_DIR"]) / "routes"
    record = state / "gt.json"
    settled = [world.settled(task) for task in tasks]
    assert all(task.result == "hi" for task in settled)
    assert (state / "gt.log").read_text().count("listening") == 1
    running = json.loads(record.read_text())
    process = proc_ref(running["pid"])
    assert owners[0].dg("close", settled[0].thread_id).code == 0
    assert gemini_call(running["port"], "gemini-x", "wrong")[0] == 401
    assert owners[1].dg("close", settled[1].thread_id).code == 0
    world.until(lambda: not is_running(process))
    assert not record.exists()
    resumed = owners[1].dg("queue", settled[1].thread_id, input="@say again")
    assert world.settled(resumed.json["task_id"]).result == "again"
    assert (state / "gt.log").read_text().count("listening") == 2


def test_proxy_start_failure_refuses_with_the_cause(world: World) -> None:
    add_config(world, TRANSLATED + TRANSLATED_TARGET)
    owner = world.orchestrator(env={"EXAMPLE_API_KEY": CANARY})
    key = Path(world.env["DG_STATE_DIR"]) / "routes/gt.key"
    key.mkdir(parents=True)
    ran = owner.dg("start", "translated", "--request-id", "retry", input="@say hi")
    assert ran.error["kind"] == "proxy_failed"
    assert str(key) in ran.error["message"]
    assert not list(world.store.requests_dir.glob("*/retry"))
    assert not world.store.tasks().tasks


def full_access_only() -> WorkerCapabilities:
    return WorkerCapabilities(
        can_ask_questions=False,
        can_request_approval=False,
        can_resume=False,
        modes=("full-access",),
    )


def test_a_full_access_only_worker_needs_a_pinned_mode() -> None:
    target = Target(name="pa", harness="pa", model="m")
    caps = full_access_only()
    refused = resolve_modes(None, target, "auto", Limits(), caps)
    assert refused == Refusal(
        kind="permissions_unsupported", fields={"permissions": "auto", "supported": "full-access"}
    )
    pinned = replace(target, permissions="full-access")
    assert (
        resolve_modes(None, pinned, "auto", Limits(max_permissions="full-access"), caps)
        == "full-access"
    )


def test_each_user_gets_a_stable_port_of_their_own() -> None:
    first, second = default_port(1000, "gt"), default_port(1001, "gt")
    assert first != second
    assert default_port(1000, "gt") == first != default_port(1000, "other")
    assert all(PORT_BASE <= port < PORT_BASE + PORT_SPAN for port in (first, second))


def test_a_record_naming_a_foreign_process_is_dropped_without_signalling_it(
    tmp_path: Path,
) -> None:
    config = RouteConfig(name="gt", kind=KIND, upstream="http://127.0.0.1:9", api_key_env="K")
    route = GeminiTranslatorRoute(config, tmp_path)
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        route.folder.mkdir(parents=True)
        record = {"pid": stranger.pid, "port": any_free_port(), "fingerprint": "x"}
        route.record_path.write_text(json.dumps(record))
        assert route.running() is None
        assert route.stop_locked() is False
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


def proxy(world: World, explicit_config: bool = False) -> int:
    add_config(world, TRANSLATED_TARGET)
    world.env.update(EXAMPLE_API_KEY=CANARY, EXAMPLE_TEAM="t7")
    args = ("--config-dir", world.env.pop("DG_CONFIG_DIR")) if explicit_config else ()
    owner = world.orchestrator()
    ran = owner.dg(*args, "start", "translated", "--title", "t", input="@say hi")
    assert ran.code == 0, ran
    return json.loads((Path(world.env["DG_STATE_DIR"]) / "routes/gt.json").read_text())["port"]


@pytest.mark.parametrize("explicit_config", [False, True])
@pytest.mark.slow
def test_proxy_maps_names_and_forwards_headers(world: World, explicit_config: bool) -> None:
    Upstream.seen.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    upstream = f"{ORIGIN}:{server.server_address[1]}/v1"
    add_config(
        world,
        "[routes.gt]\n"
        'kind = "proxy"\n'
        f'upstream = "{upstream}"\n'
        'api_key_env = "EXAMPLE_API_KEY"\n'
        'headers = { "X-Team" = "$EXAMPLE_TEAM" }\n'
        'models = { "gemini-x" = "upstream-x" }\n',
    )
    try:
        port = proxy(world, explicit_config)
        state = Path(world.env["DG_STATE_DIR"]) / "routes"
        key = (state / "gt.key").read_text().strip()
        assert (state / "gt.key").stat().st_mode & 0o077 == 0
        status, text = gemini_call(port, "gemini-x", key)
        assert status == 200 and '"po"' in text and '"ng"' in text
        assert '"promptTokenCount": 7' in text
        assert Upstream.seen[-1]["body"]["model"] == "upstream-x"
        assert Upstream.seen[-1]["team"] == "t7"
        assert gemini_call(port, "gemini-unknown", key)[0] == 404
        assert gemini_call(port, "gemini-x", "wrong")[0] == 401
        assert CANARY not in (state / "gt.log").read_text()
    finally:
        server.shutdown()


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


def test_header_value_changes_invalidate_the_route_fingerprint() -> None:
    from delegate.routes.gemini_translator import fingerprint

    config = RouteConfig(name="r", kind=KIND, headers={"X-Team": "one"})
    assert fingerprint(config, {}) != fingerprint(replace(config, headers={"X-Team": "two"}), {})


def test_proxy_survives_source_upgrade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from delegate.routes import gemini_translator as gt

    route = GeminiTranslatorRoute(RouteConfig(name="r", kind=KIND), tmp_path)
    identity = gt.fingerprint(route.config, route.environ)
    record = gt.Record(pid=123, port=1234, fingerprint=identity)
    monkeypatch.setattr(route, "running", lambda: record)
    monkeypatch.setattr(route, "active_threads", lambda: ("neon.b",))
    monkeypatch.setattr(gt, "__file__", __file__)
    route.start_locked()
    assert route.running() == record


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
    assert route.stop_locked() is False
    assert (123, signal.SIGTERM) in sent and (123, signal.SIGKILL) in sent
    assert route.record_path.exists()


def test_translator_returns_gemini_errors_for_malformed_input(world: World) -> None:
    add_config(world, TRANSLATED)
    port = proxy(world)
    key = (Path(world.env["DG_STATE_DIR"]) / "routes/gt.key").read_text().strip()
    url = f"{ORIGIN}:{port}/v1beta/models/gemini-x:generateContent"
    for body in (b"{", b"[]", b'{"contents": null}'):
        request = urllib.request.Request(url, data=body, headers={"x-goog-api-key": key})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=5)
        assert error.value.code == 400, body
        assert json.load(error.value)["error"]["status"] == "INVALID_ARGUMENT", body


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
        port = proxy(world)
        try:
            key = (Path(world.env["DG_STATE_DIR"]) / "routes/gt.key").read_text().strip()
            method = "streamGenerateContent" if stream else "generateContent"
            request = urllib.request.Request(
                f"{ORIGIN}:{port}/v1beta/models/gemini-x:{method}",
                data=b"{}",
                headers={"x-goog-api-key": key},
            )
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=5)
            assert error.value.code == 502
            assert json.load(error.value)["error"]["status"] == "UNAVAILABLE"
        finally:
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
        assert route.stop_locked()
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


def test_start_serializes_process_creation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from delegate.routes import gemini_translator as gt

    route = GeminiTranslatorRoute(RouteConfig(name="r", kind=KIND), tmp_path)
    spawned = []
    spawning = threading.Event()
    contending = threading.Event()
    locked = route.locked

    def lock() -> object:
        if spawning.is_set():
            contending.set()
        return locked()

    def spawn(*args: object, **kwargs: object) -> SimpleNamespace:
        spawned.append(123)
        spawning.set()
        assert contending.wait(5)
        return SimpleNamespace(pid=123, poll=lambda: None)

    monkeypatch.setattr(gt.subprocess, "Popen", spawn)
    monkeypatch.setattr(gt, "read_health", lambda _: {"pid": 123, "route": "r"})
    monkeypatch.setattr(gt, "free", lambda _: True)

    monkeypatch.setattr(route, "locked", lock)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(route.start)
        assert spawning.wait(5)
        route.start()
        first.result()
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
    route.start()
    assert route.record().pid == 123
    assert observed
    assert all(bool(contents) for _, contents in observed)
    assert all(
        json.loads(contents)["pid"] in (1, 123)
        for path, contents in observed
        if path == route.record_path
    )
    assert route.key_path.stat().st_mode & 0o077 == 0
    assert route.record_path.stat().st_mode & 0o077 == 0


def test_server_instances_keep_their_own_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from delegate.routes import gemini_translator as gt

    configs = {
        name: RouteConfig(
            name=name, kind=KIND, upstream="http://127.0.0.1:9", api_key_env="EXAMPLE_API_KEY"
        )
        for name in ("one", "two")
    }
    monkeypatch.setattr(gt, "load_config", lambda: SimpleNamespace(routes=configs))
    monkeypatch.setattr(
        gt, "resolve_secret", lambda _: SimpleNamespace(get_secret_value=lambda: "local")
    )
    monkeypatch.setattr(gt.signal, "signal", lambda *args: None)
    monkeypatch.setattr(gt.TranslatorServer, "service_actions", lambda self: None)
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


def test_proxy_credential_change_refuses_reuse(world: World) -> None:
    add_config(world, TRANSLATED + TRANSLATED_TARGET)
    owner = world.orchestrator(env={"EXAMPLE_API_KEY": CANARY})
    task = owner.delegate("@gate", target="translated")
    other = world.orchestrator(env={"EXAMPLE_API_KEY": "changed"})
    ran = other.dg("start", "translated", input="@say hi")
    assert ran.error["kind"] == "route_busy"
    assert task.rpartition(".")[0] in ran.error["message"]


def test_shared_translator_is_pruned_from_descendants(world: World) -> None:
    import os

    from delegate.config import load_config
    from delegate.procs import descendants
    from delegate.registry import deps
    from delegate.supervisor import daemons

    add_config(world, TRANSLATED)
    env = {**world.env, "EXAMPLE_API_KEY": CANARY}
    services = deps(env, load_config(environ=env))
    route = services.routes["gt"]
    assert isinstance(route, GeminiTranslatorRoute)
    route.start()
    try:
        process = route.running()
        assert process is not None
        children = descendants([os.getpid()], prune=daemons(services))
        assert process.pid not in {child.pid for child in children}
    finally:
        route.client.close()
        with route.locked():
            route.stop_locked()


def test_unpublished_proxy_client_prevents_restart(world: World) -> None:
    from delegate.config import load_config
    from delegate.registry import deps
    from delegate.tasks import start_route

    add_config(world, TRANSLATED + TRANSLATED_TARGET)
    env = {**world.env, "EXAMPLE_API_KEY": CANARY}
    config = load_config(environ=env).routes["gt"]
    state = Path(env["DG_STATE_DIR"])
    route = GeminiTranslatorRoute(config, state, environ=env)
    route.start()
    try:
        changed = {**env, "EXAMPLE_API_KEY": "changed"}
        services = deps(changed, load_config(environ=changed))
        refusal = start_route(services, services.config.targets["translated"])
        assert refusal.kind == "route_starting"
        assert refusal.fields == {"route": "gt"}
    finally:
        route.client.close()
        with route.locked():
            route.stop_locked()


def test_upgrade_from_proxy_without_credential_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    import psutil

    from delegate.routes import gemini_translator as gt

    config = RouteConfig(name="r", kind=KIND, api_key_env="TOKEN", upstream="https://example.com")
    shape = {
        "source": "bacc875aae4eba99e94757db086bf44f1121d43cd158259a03b5b8ef4e2cbb06",
        "upstream": config.upstream,
        "key_env": "TOKEN",
        "headers": {},
        "models": {},
    }
    old = hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()
    route = GeminiTranslatorRoute(config, tmp_path, environ={"TOKEN": "same"})
    current = gt.Record(pid=psutil.Process().pid, port=1234, fingerprint=old)
    monkeypatch.setattr(route, "running", lambda: current)
    monkeypatch.setattr(route, "active_threads", lambda: ("neon.b",))
    monkeypatch.setattr(psutil.Process, "environ", lambda self: {"TOKEN": "same"})
    route.start_locked()
    route.environ["TOKEN"] = "changed"
    with pytest.raises(gt.RouteBusy):
        route.start_locked()
