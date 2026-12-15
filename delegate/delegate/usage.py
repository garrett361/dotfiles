"""Pricing and usage totals over the per-turn Usage records defined in types."""

import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from delegate.types import FORBID, Refusal, Usage

PER_TOKENS = 1_000_000


@dataclass(frozen=True, kw_only=True, slots=True)
class Price:
    """USD per million tokens; a missing cache price falls back to the input price."""

    __pydantic_config__ = FORBID

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None


PriceTable = Mapping[str, Price]


@dataclass(frozen=True, kw_only=True, slots=True)
class UsageTotals:
    """Constant-size counters summed over turns, tasks, threads or a delegation tree."""

    __pydantic_config__ = FORBID

    turns: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    notional_usd: float = 0.0
    unpriced_turns: int = 0
    incomplete_turns: int = 0

    def __add__(self, other: "UsageTotals") -> "UsageTotals":
        return UsageTotals(
            turns=self.turns + other.turns,
            input_tokens=self.input_tokens + other.input_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            notional_usd=self.notional_usd + other.notional_usd,
            unpriced_turns=self.unpriced_turns + other.unpriced_turns,
            incomplete_turns=self.incomplete_turns + other.incomplete_turns,
        )


def cost(usage: Usage, prices: PriceTable) -> float | None:
    """The turn's price in USD from the table, or None if its model has no price."""
    price = prices.get(usage.model)
    if price is None:
        return None
    cache_read = price.input if price.cache_read is None else price.cache_read
    cache_write = price.input if price.cache_write is None else price.cache_write
    uncached = max(usage.input_tokens - usage.cache_read_tokens - usage.cache_write_tokens, 0)
    return (
        uncached * price.input
        + usage.cache_read_tokens * cache_read
        + usage.cache_write_tokens * cache_write
        + usage.output_tokens * price.output
    ) / PER_TOKENS


def turn_totals(usage: Usage, prices: PriceTable) -> UsageTotals:
    """One turn as totals; subscription usage counts as notional, never as real dollars."""
    turn_cost = cost(usage, prices)
    real = usage.billing != "subscription"
    return UsageTotals(
        turns=1,
        input_tokens=usage.input_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens or 0,
        cost_usd=(turn_cost or 0.0) if real else 0.0,
        notional_usd=0.0 if real else (turn_cost or 0.0),
        unpriced_turns=int(turn_cost is None),
        incomplete_turns=int(usage.status != "complete"),
    )


def summed(items: Iterable[UsageTotals]) -> UsageTotals:
    return sum(items, UsageTotals())


def delta(current: Usage, previous: Usage | None) -> Usage:
    """One turn's usage from a harness's running totals; a counter that went down restarted."""
    if previous is None or current.input_tokens < previous.input_tokens:
        return current
    return replace(
        current,
        input_tokens=current.input_tokens - previous.input_tokens,
        cache_read_tokens=max(current.cache_read_tokens - previous.cache_read_tokens, 0),
        cache_write_tokens=max(current.cache_write_tokens - previous.cache_write_tokens, 0),
        output_tokens=max(current.output_tokens - previous.output_tokens, 0),
        reasoning_tokens=(
            None
            if current.reasoning_tokens is None
            else max(current.reasoning_tokens - (previous.reasoning_tokens or 0), 0)
        ),
        reported_cost_usd=(
            None
            if current.reported_cost_usd is None
            else max(current.reported_cost_usd - (previous.reported_cost_usd or 0.0), 0.0)
        ),
    )


def over_budget(spent: UsageTotals, max_cost_usd: float | None) -> Refusal | None:
    """A budget_exceeded refusal once a tree's real-dollar spend reaches the limit."""
    if max_cost_usd is None or spent.cost_usd < max_cost_usd:
        return None
    return Refusal(
        kind="budget_exceeded",
        fields={"spent": f"{spent.cost_usd:.2f}", "limit": f"{max_cost_usd:.2f}"},
    )


def parse_prices(table: Mapping[str, Mapping[str, float]]) -> dict[str, Price]:
    """Prices keyed by model id, from a mapping of model id to rates."""
    from pydantic import TypeAdapter

    return TypeAdapter(dict[str, Price]).validate_python(table)


def load_prices(path: Path) -> dict[str, Price]:
    """A local price file: one TOML table per model id with input, output and cache rates."""
    return parse_prices(tomllib.loads(path.read_text()))
