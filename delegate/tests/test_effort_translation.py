"""Effort reaches the upstream: agy's recorded thinking settings, through the translator."""

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from conftest import World

from delegate.routes.gemini_translator import ORIGIN, openai_request
from tests.test_routes import CANARY, Upstream, add_config, dg

SHAPES = [
    json.loads(line)
    for line in (Path(__file__).parent / "fixtures" / "agy" / "effort-shapes.jsonl")
    .read_text()
    .splitlines()
]
MODELS = sorted({shape["model"] for shape in SHAPES})


def send(port: int, key: str, shape: dict) -> None:
    body = {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "generationConfig": shape["generationConfig"],
    }
    url = f"{ORIGIN}:{port}/v1beta/models/{shape['model']}:streamGenerateContent?alt=sse"
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"x-goog-api-key": key}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        response.read()


@pytest.mark.slow
def test_every_effort_agy_sends_reaches_the_upstream_as_its_reasoning_effort(world: World) -> None:
    Upstream.seen.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    models = ", ".join(f'"{model}" = "upstream-{model}"' for model in MODELS)
    add_config(
        world,
        "[routes.gt]\n"
        'kind = "gemini-translator"\n'
        f'upstream = "{ORIGIN}:{server.server_address[1]}/v1"\n'
        'key_env = "EXAMPLE_API_KEY"\n'
        f"models = {{ {models} }}\n",
    )
    env = {**world.env, "EXAMPLE_API_KEY": CANARY}
    try:
        started = dg(env, "route", "start", "gt")
        key = (Path(world.env["DG_STATE_DIR"]) / "routes" / "gt.key").read_text().strip()
        received = {}
        for shape in SHAPES:
            send(started["port"], key, shape)
            body = Upstream.seen[-1]["body"]
            received[(shape["model"], shape["effort"])] = body.get("reasoning_effort")
    finally:
        dg(env, "route", "stop", "gt")
        server.shutdown()
    assert received == {(shape["model"], shape["effort"]): shape["effort"] for shape in SHAPES}


@pytest.mark.parametrize(
    ("budget", "effort"),
    [(0, "none"), (1024, "low"), (4096, "medium"), (16384, "high"), (32768, "xhigh"), (-1, "high")],
)
def test_a_thinking_budget_maps_to_the_nearest_reasoning_effort(budget: int, effort: str) -> None:
    body = {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "generationConfig": {"thinkingConfig": {"thinkingBudget": budget}},
    }
    assert openai_request("upstream-x", body, stream=False)["reasoning_effort"] == effort
