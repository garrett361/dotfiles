from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from delegate.types import Billing, Refusal, Usage
from delegate.usage import (
    Price,
    UsageTotals,
    cost,
    delta,
    load_prices,
    over_budget,
    parse_prices,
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
