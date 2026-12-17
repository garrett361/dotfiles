import asyncio
import os
import signal
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import World
from pydantic import ValidationError
from support import in_process

from delegate.listing import Bucket
from delegate.output import bucket_json
from delegate.store import is_running
from delegate.types import Billing, Refusal, Usage
from delegate.usage import (
    Price,
    UsageTotals,
    cost,
    delta,
    load_prices,
    over_budget,
    parse_prices,
    replace_snapshot,
    turn_totals,
)

PRICES = {
    "full": Price(input=2.0, output=10.0, cache_read=0.5, cache_write=4.0),
    "no-cache-prices": Price(input=2.0, output=10.0),
}


def usage(
    model: str = "full",
    billing: Billing = "api",
    input_tokens: int = 1_000_000,
    cache_read: int = 0,
    cache_write: int = 0,
    output: int = 0,
    reasoning: int | None = None,
    reported: float | None = None,
) -> Usage:
    return Usage(
        harness="fake",
        model=model,
        billing=billing,
        status="complete",
        input_tokens=input_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=output,
        reasoning_tokens=reasoning,
        reported_cost_usd=reported,
    )


COSTS = {
    "uncached input": (usage(), 2.0),
    "output": (usage(input_tokens=0, output=1_000_000), 10.0),
    "cache reads and writes at their own prices": (
        usage(input_tokens=3_000_000, cache_read=1_000_000, cache_write=1_000_000),
        2.0 + 0.5 + 4.0,
    ),
    "missing cache prices fall back to the input price": (
        usage("no-cache-prices", input_tokens=2_000_000, cache_read=1_000_000),
        4.0,
    ),
    "an unpriced model has no cost": (usage("unknown"), None),
}


@pytest.mark.parametrize(("turn", "expected"), COSTS.values(), ids=COSTS.keys())
def test_cost_prices_each_token_class(turn: Usage, expected: float | None) -> None:
    assert cost(turn, PRICES) == expected


TOTALS = {
    "api usage is real dollars": (
        usage(),
        UsageTotals(turns=1, input_tokens=1_000_000, cost_usd=2.0),
    ),
    "subscription usage is only notional": (
        usage(billing="subscription"),
        UsageTotals(turns=1, input_tokens=1_000_000, notional_usd=2.0),
    ),
    "unknown billing counts as real dollars": (
        usage(billing="unknown"),
        UsageTotals(turns=1, input_tokens=1_000_000, cost_usd=2.0),
    ),
    "an unpriced turn falls back to the reported cost": (
        usage("unknown", reported=0.25),
        UsageTotals(turns=1, input_tokens=1_000_000, cost_usd=0.25),
    ),
    "an unpriced turn with no reported cost names its model": (
        usage("unknown"),
        UsageTotals(turns=1, input_tokens=1_000_000, unpriced_turns=1, unpriced_model="unknown"),
    ),
    "an unpriced subscription turn is only notional": (
        usage("unknown", billing="subscription"),
        UsageTotals(turns=1, input_tokens=1_000_000),
    ),
    "a partial report is counted as incomplete": (
        replace(usage(output=5, reasoning=3), status="partial"),
        UsageTotals(
            turns=1,
            input_tokens=1_000_000,
            output_tokens=5,
            reasoning_tokens=3,
            cost_usd=2.00005,
            incomplete_turns=1,
        ),
    ),
}


@pytest.mark.parametrize(("turn", "expected"), TOTALS.values(), ids=TOTALS.keys())
def test_turn_totals_keep_subscription_usage_out_of_real_dollars(
    turn: Usage, expected: UsageTotals
) -> None:
    expected = replace(
        expected,
        unknown_reasoning_turns=int(turn.reasoning_tokens is None),
        unpriced_reasoning_turns=int(turn.reasoning_tokens is None or turn.model not in PRICES),
        reasoning_cost_usd=0.00003 if turn.reasoning_tokens == 3 else 0.0,
    )
    assert turn_totals(turn, PRICES) == expected


def test_totals_sum_across_tasks_threads_and_trees() -> None:
    turns = (usage(), usage(output=1_000_000), usage("unpriced-a"), usage("unpriced-b"))
    task_a = sum((turn_totals(turn, PRICES) for turn in turns), UsageTotals())
    task_b = turn_totals(usage(billing="subscription", reasoning=7), PRICES)
    tree = task_b + task_a
    assert tree == UsageTotals(
        turns=5,
        input_tokens=5_000_000,
        output_tokens=1_000_000,
        reasoning_tokens=7,
        unknown_reasoning_turns=4,
        unpriced_reasoning_turns=4,
        reasoning_cost_usd=0.00007,
        cost_usd=14.0,
        notional_usd=2.0,
        unpriced_turns=2,
        unpriced_model="unpriced-a",
    )


DELTAS = {
    "the first report is the turn": (
        None,
        usage(input_tokens=100, output=10),
        usage(input_tokens=100, output=10),
    ),
    "running totals are diffed": (
        usage(input_tokens=100, cache_read=40, output=10, reasoning=4, reported=0.5),
        usage(input_tokens=250, cache_read=90, output=30, reasoning=10, reported=1.25),
        usage(input_tokens=150, cache_read=50, output=20, reasoning=6, reported=0.75),
    ),
    "a counter that went down restarted": (
        usage(input_tokens=500, output=50),
        usage(input_tokens=120, output=7),
        usage(input_tokens=120, output=7),
    ),
    "unreported reasoning stays unreported": (
        usage(input_tokens=100, reasoning=None),
        usage(input_tokens=150, reasoning=None),
        usage(input_tokens=50, reasoning=None),
    ),
}


@pytest.mark.parametrize(("previous", "current", "expected"), DELTAS.values(), ids=DELTAS.keys())
def test_delta_turns_running_totals_into_per_turn_usage(
    previous: Usage | None, current: Usage, expected: Usage
) -> None:
    assert delta(current, previous) == expected


BUDGETS = {
    "no limit": (UsageTotals(cost_usd=1e9), None, None),
    "under the limit": (UsageTotals(cost_usd=4.99), 5.0, None),
    "at the limit": (
        UsageTotals(cost_usd=5.0),
        5.0,
        Refusal(kind="budget_exceeded", fields={"spent": "5.00", "limit": "5.00"}),
    ),
    "notional spend never trips it": (UsageTotals(notional_usd=1e9), 5.0, None),
    "unpriced turns under a limit name the model": (
        UsageTotals(cost_usd=1.0, unpriced_turns=1, unpriced_model="org/m"),
        5.0,
        Refusal(kind="budget_unpriced", fields={"model": "org/m", "limit": "5.00"}),
    ),
    "unpriced turns without a limit are allowed": (
        UsageTotals(unpriced_turns=1, unpriced_model="org/m"),
        None,
        None,
    ),
}


@pytest.mark.parametrize(("spent", "limit", "expected"), BUDGETS.values(), ids=BUDGETS.keys())
def test_over_budget_refuses_new_delegations_once_real_spend_reaches_the_limit(
    spent: UsageTotals, limit: float | None, expected: Refusal | None
) -> None:
    assert over_budget(spent, limit) == expected


def test_prices_load_from_a_local_file(tmp_path: Path) -> None:
    path = tmp_path / "prices.toml"
    path.write_text(
        '["org/model-a"]\ninput = 1.5\noutput = 6\n\n[b]\ninput = 1\noutput = 2\ncache_read = 0.1\n'
    )
    assert load_prices(path) == {
        "org/model-a": Price(input=1.5, output=6.0),
        "b": Price(input=1.0, output=2.0, cache_read=0.1),
    }


def test_a_misspelled_price_field_is_refused() -> None:
    with pytest.raises(ValidationError):
        parse_prices({"m": {"input": 1.0, "output": 2.0, "cache_reed": 0.1}})


def output(total: UsageTotals) -> dict:
    return bucket_json(Bucket(harness="fake", model="full", tasks=1, usage=total))


def test_unknown_reasoning_does_not_render_as_zero() -> None:
    row = output(turn_totals(usage(output=20), PRICES))
    assert row["reasoning_tokens"] is None
    assert row["reasoning_cost_usd"] is None
    assert row["reasoning_output_share"] is None


def test_known_reasoning_cost_and_share() -> None:
    row = output(turn_totals(usage(output=20, reasoning=5), PRICES))
    assert row["reasoning_tokens"] == 5
    assert row["reasoning_cost_usd"] == 0.00005
    assert row["reasoning_output_share"] == 0.25


def test_replacing_unknown_live_usage_can_recover_known_reasoning() -> None:
    unknown = turn_totals(usage(output=20), PRICES)
    known = turn_totals(usage(output=20, reasoning=5), PRICES)
    assert output(unknown + known)["reasoning_tokens"] is None
    replaced = replace_snapshot(unknown + known, unknown, known)
    assert output(replaced)["reasoning_tokens"] == 10
    assert output(replaced)["reasoning_output_share"] == 0.25


@pytest.mark.slow
def test_restart_recovers_every_queued_task_in_order(world: World) -> None:
    owner = world.orchestrator()
    first = owner.delegate("@gate")
    world.started(first)
    queued = [owner.dg("send", first, input=f"@say queued-{i}").json["task_id"] for i in range(3)]
    supervisor = world.task(first).supervisor
    assert supervisor is not None
    os.kill(supervisor.pid, signal.SIGKILL)
    world.until(lambda: not is_running(supervisor))
    later = owner.dg("send", first, input="@say later")
    assert later.code == 0, later
    world.settled(later.json["task_id"])
    assert [world.task(task).result for task in queued] == [f"queued-{i}" for i in range(3)]
    times = [world.task(task).finished_at for task in queued]
    assert all(value is not None for value in times)
    assert times == sorted(times)


def test_top_level_help_starts_with_workflow_guide() -> None:
    from delegate.cli import build_parser

    help_text = build_parser().format_help()
    assert help_text.index("Delegate work") < help_text.index("usage:")
    verbose_help = build_parser(verbose_help=True).format_help()
    assert verbose_help.index("Delegation guide.") < verbose_help.index("usage:")
    assert "dg send ID" in help_text


def test_top_level_help_omits_subcommand_descriptions() -> None:
    from delegate.cli import build_parser, help_text

    flat_top = " ".join(build_parser().format_help().split())
    assert help_text("wait").split("\n", 1)[0] not in flat_top
    assert "positional arguments:" not in flat_top


def test_mcp_capabilities_returns_the_same_workflow_guide(world: World) -> None:
    import asyncio

    from test_mcp import call, connected

    async def scenario() -> tuple[dict, dict]:
        async with connected(world) as client:
            return await call(client, "capabilities"), await call(
                client, "capabilities", verbose=True
            )

    compact, verbose = asyncio.run(scenario())
    assert "guide" not in compact
    from delegate.prompts.render import render_guide

    assert verbose["guide"] == render_guide()
    assert "dg send ID" in verbose["guide"]


def test_upstream_prices_are_cached_and_used_for_mapped_models(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import io
    import json
    import urllib.request
    from dataclasses import replace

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
    cache.write_text("{}")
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
    lines = [
        line
        for line in owner.dg("usage", json_output=False).stdout.strip().splitlines()
        if " tasks " in line
    ]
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
    lines = [
        line
        for line in owner.dg("usage", json_output=False).stdout.strip().splitlines()
        if " tasks " in line
    ]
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
