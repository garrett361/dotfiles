import asyncio
import os
import signal

import pytest
from conftest import World

from delegate.store import is_running


@pytest.mark.slow
def test_restart_recovers_every_queued_task_in_order(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@gate")
    world.started(first)
    queued = [
        owner.dg("send", first, "--mode", "queue", input=f"@say queued-{i}").json["task_id"]
        for i in range(3)
    ]
    supervisor = world.task(first).supervisor
    assert supervisor is not None
    os.kill(supervisor.pid, signal.SIGKILL)
    world.until(lambda: not is_running(supervisor))
    later = owner.dg("send", first, "--mode", "queue", input="@say later")
    assert later.code == 0, later
    world.settled(later.json["task_id"])
    assert [world.task(task).result for task in queued] == [f"queued-{i}" for i in range(3)]
    times = [world.task(task).finished_at for task in queued]
    assert all(value is not None for value in times)
    assert times == sorted(times)


def test_top_level_help_starts_with_workflow_guide() -> None:
    from delegate.cli import build_parser

    help_text = build_parser().format_help()
    assert help_text.index("Delegation workflow.") < help_text.index("usage:")
    assert "dg send ID" in help_text


def test_top_level_help_omits_subcommand_descriptions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from delegate.cli import build_parser, help_text, main

    flat_top = " ".join(build_parser().format_help().split())
    delegate_summary = help_text("delegate").split("\n", 1)[0]
    wait_summary = help_text("wait").split("\n", 1)[0]
    assert delegate_summary not in flat_top
    assert wait_summary not in flat_top
    assert "positional arguments:" not in flat_top
    with pytest.raises(SystemExit) as exit_info:
        main(["wait", "--help"])
    assert exit_info.value.code == 0
    assert wait_summary in capsys.readouterr().out


def test_mcp_capabilities_returns_the_same_workflow_guide(world: World) -> None:
    import asyncio

    from test_mcp import call, connected

    from delegate.cli import build_parser

    async def scenario() -> dict:
        async with connected(world) as client:
            return await call(client, "capabilities")

    result = asyncio.run(scenario())
    assert result["guide"] in build_parser().format_help()
    assert "dg send ID" in result["guide"]


def test_upstream_prices_are_cached_and_used_for_mapped_models(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import io
    import json
    import urllib.request
    from dataclasses import replace

    from test_failure_paths import in_process

    from delegate.config import RouteConfig
    from delegate.routes.native import DirectRoute
    from delegate.supervisor import Shell
    from delegate.usage import Price

    calls = []

    def fetch(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        calls.append(request.full_url)
        return io.BytesIO(
            json.dumps(
                {
                    "data": [
                        {
                            "id": "upstream-model",
                            "pricing": {
                                "prompt": "0.000002",
                                "completion": "0.000006",
                                "input_cache_read": "0.000001",
                            },
                        }
                    ]
                }
            ).encode()
        )

    monkeypatch.setattr(urllib.request, "urlopen", fetch)
    store, deps, task = in_process(world, "@say done", lambda: 1.0)
    route_config = RouteConfig(
        name="priced",
        kind="direct",
        upstream="https://example.com/v1",
        prices="upstream",
        models={"scripted": "upstream-model"},
    )
    thread = store.thread(task.thread_id)
    thread = replace(thread, target=replace(thread.target, route="priced"))
    route = DirectRoute(route_config, state=store.root)
    deps = replace(
        deps, routes={"priced": route}, config=replace(deps.config, routes={"priced": route_config})
    )

    async def scenario() -> None:
        async with asyncio.TaskGroup() as group:
            first = Shell(thread, deps, group, io.StringIO())
            await first.pricing
            second = Shell(thread, deps, group, io.StringIO())
            await second.pricing
            assert first.prices["upstream-model"] == Price(input=2, output=6, cache_read=1)
            assert second.prices == first.prices

    asyncio.run(scenario())
    assert calls == ["https://example.com/v1/models"]
    cache = next((store.root / "prices").glob("*.json"))
    assert json.loads(cache.read_text())["schema_version"] == 1
    cache.write_text(json.dumps({"schema_version": 1}))
    assert route.prices()["upstream-model"] == Price(input=2, output=6, cache_read=1)
    assert len(calls) == 2


def test_translator_passes_reported_cost_in_plain_and_streamed_usage() -> None:
    from delegate.routes.gemini_translator import usage_metadata

    assert usage_metadata({"prompt_tokens": 2, "cost": 0.125})["cost"] == 0.125
    assert usage_metadata({"cost": 0})["cost"] == 0


def test_only_native_signins_are_subscription_billing(world: World) -> None:
    from delegate.config import Target
    from delegate.harnesses.agy import AgyWorker
    from delegate.harnesses.base import SessionSpec
    from delegate.harnesses.claude import ClaudeSession, SystemFrame
    from delegate.harnesses.codex import billing
    from delegate.harnesses.codex_protocol import Account, AccountResult
    from delegate.routes.base import RouteEnv
    from delegate.types import NativeSessionId

    assert AgyWorker().billing(RouteEnv()) == "metered"
    account = AccountResult(requiresOpenaiAuth=False, account=Account(type="chatgpt"))
    assert billing(account, RouteEnv(api_key="example")) == "metered"
    for route in (RouteEnv(base_url="https://example.com"), RouteEnv(api_key="example")):
        spec = SessionSpec(
            target=Target(name="test", harness="claude", model="example"),
            cwd=world.root,
            env={},
            route=route,
            runtime_mode="full-access",
            interaction_mode="default",
        )
        session = ClaudeSession(spec, NativeSessionId("example"))
        asyncio.run(
            session.on_system(SystemFrame(type="system", subtype="init", apiKeySource="none"))
        )
        assert session.billing == "metered"


@pytest.mark.slow
def test_usage_session_survives_owner_process_change(world: World) -> None:
    from dataclasses import replace

    owner = world.orchestrator()
    task_id = owner.delegate("@usage 100 50")
    world.settled(task_id)
    owner.dg("close", task_id)
    thread = world.store.thread(world.task(task_id).thread_id)
    world.store.save(
        replace(thread, owner=replace(thread.owner, proc=replace(thread.owner.proc, pid=99999999)))
    )
    assert owner.dg("usage").json["total"]["tasks"] == 0
    resumed = owner.dg("usage", "--session")
    assert resumed.code == 0, resumed
    assert resumed.json["total"]["tasks"] == 1
    assert resumed.json["total"]["input_tokens"] == 100


@pytest.mark.slow
def test_usage_buckets_name_the_upstream_model_and_align_long_names(world: World) -> None:
    from pathlib import Path

    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text()
        + '\n[routes.mapped]\nkind = "direct"\n'
        + 'models = { scripted = "example/a-very-long-upstream-model-name" }\n'
        + '[targets.mapped]\nharness = "fake"\nmodel = "scripted"\nroute = "mapped"\n'
    )
    owner = world.orchestrator()
    for target in ("fake", "mapped"):
        world.settled(owner.delegate("@usage 10 5", target=target))
    result = owner.dg("usage")
    assert {row["model"] for row in result.json["buckets"]} == {
        "scripted",
        "example/a-very-long-upstream-model-name",
    }
    lines = owner.dg("usage", json_output=False).stdout.strip().splitlines()
    assert len({line.index(" tasks ") for line in lines}) == 1


@pytest.mark.parametrize("route", ["key", "endpoint", "native"])
def test_codex_billing_respects_route_and_native_login(route: str) -> None:
    from delegate.harnesses.codex import billing
    from delegate.harnesses.codex_protocol import Account, AccountResult
    from delegate.routes.base import RouteEnv

    account = AccountResult(requiresOpenaiAuth=False, account=Account(type="chatgpt"))
    env = RouteEnv(
        api_key="example" if route == "key" else None,
        base_url="https://example.com" if route == "endpoint" else None,
    )
    assert billing(account, env) == ("subscription" if route == "native" else "metered")


@pytest.mark.parametrize("authentication", ["key", "endpoint", "env", "native"])
def test_claude_billing_respects_route_and_native_login(world: World, authentication: str) -> None:
    from delegate.config import Target
    from delegate.harnesses.base import SessionSpec
    from delegate.harnesses.claude import API_KEY_ENV, ClaudeSession, SystemFrame
    from delegate.routes.base import RouteEnv
    from delegate.types import NativeSessionId

    route = RouteEnv(
        api_key="example" if authentication == "key" else None,
        base_url="https://example.com" if authentication == "endpoint" else None,
    )
    spec = SessionSpec(
        target=Target(name="test", harness="claude", model="example"),
        cwd=world.root,
        env={API_KEY_ENV: "example"} if authentication == "env" else {},
        route=route,
        runtime_mode="full-access",
        interaction_mode="default",
    )
    session = ClaudeSession(spec, NativeSessionId("example"))
    asyncio.run(session.on_system(SystemFrame(type="system", subtype="init", apiKeySource="none")))
    assert session.billing == ("subscription" if authentication == "native" else "metered")


@pytest.mark.parametrize("stream", [False, True])
def test_translator_response_preserves_upstream_cost(stream: bool) -> None:
    import json

    from delegate.routes.gemini_translator import gemini_response, gemini_stream

    response = {
        "choices": [
            {"message": {"content": "done"}, "delta": {"content": "done"}, "finish_reason": "stop"}
        ],
        "usage": {"cost": 0.125},
    }
    if stream:
        translated = list(
            gemini_stream([b"data: " + json.dumps(response).encode(), b"data: [DONE]"], False)
        )[-1]
    else:
        translated = gemini_response(response, False)
    assert translated["usageMetadata"]["cost"] == 0.125


def test_upstream_price_source_requires_an_endpoint_before_allocation(world: World) -> None:
    from pathlib import Path

    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text() + '\n[routes.invalid]\nkind = "direct"\nprices = "upstream"\n'
    )
    result = world.orchestrator().dg("delegate", "fake", input="@say nope")
    assert result.code != 0
    assert world.store.tasks().tasks == ()


@pytest.mark.slow
def test_usage_columns_align_without_model_mapping(world: World) -> None:
    from pathlib import Path

    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text()
        + '\n[targets.long]\nharness = "fake"\n'
        + 'model = "example/a-model-name-longer-than-thirty-characters"\n'
    )
    owner = world.orchestrator()
    for target in ("fake", "long"):
        world.settled(owner.delegate("@usage 10 5", target=target))
    lines = owner.dg("usage", json_output=False).stdout.strip().splitlines()
    assert len({line.index(" tasks ") for line in lines}) == 1


def test_missing_local_price_file_refuses_before_allocation(world: World) -> None:
    from pathlib import Path

    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text()
        + f'\n[routes.priced]\nkind = "direct"\nprices = "{world.root / "missing.toml"}"\n'
        + '[targets.priced]\nharness = "fake"\nmodel = "scripted"\nroute = "priced"\n'
    )
    result = world.orchestrator().dg("delegate", "priced", input="@say nope")
    assert result.code != 0
    assert world.store.tasks().tasks == ()


def test_local_route_prices_meter_the_mapped_model(world: World) -> None:
    from pathlib import Path

    prices = world.root / "prices.toml"
    prices.write_text('["example/upstream"]\ninput = 2\noutput = 6\n')
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text()
        + f'\n[routes.priced]\nkind = "direct"\nprices = "{prices}"\n'
        + 'models = { scripted = "example/upstream" }\n'
        + '[targets.priced]\nharness = "fake"\nmodel = "scripted"\nroute = "priced"\n'
    )
    owner = world.orchestrator()
    task = world.settled(owner.delegate("@usage 1000000 1000000 0 subscription", target="priced"))
    assert task.usage.cost_usd == 8
    assert task.usage.notional_usd == 0
    assert owner.dg("usage").json["buckets"][0]["model"] == "example/upstream"


@pytest.mark.slow
def test_usage_maps_legacy_threads_without_a_saved_upstream_name(world: World) -> None:
    from dataclasses import replace
    from pathlib import Path

    owner = world.orchestrator()
    task_id = owner.delegate("@usage 10 5")
    world.settled(task_id)
    owner.dg("close", task_id)
    thread = world.store.thread(world.task(task_id).thread_id)
    world.store.save(
        replace(thread, target=replace(thread.target, route="mapped"), usage_model=None)
    )
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text()
        + '\n[routes.mapped]\nkind = "direct"\nmodels = { scripted = "example/upstream" }\n'
    )
    assert owner.dg("usage").json["buckets"][0]["model"] == "example/upstream"


def test_malformed_upstream_price_url_is_a_config_issue(world: World) -> None:
    from pathlib import Path

    from delegate.config import check_config

    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text()
        + '\n[routes.invalid]\nkind = "direct"\nprices = "upstream"\n'
        + 'upstream = "https://example.com["\n'
    )
    loaded, issues = check_config(config, environ=world.env)
    assert loaded is None
    assert any(issue.kind == "invalid_value" for issue in issues)
