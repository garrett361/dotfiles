"""Pricing and usage totals over the per-turn Usage records defined in types."""

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path

from delegate.types import FORBID, Refusal, Usage

PER_TOKENS = 1_000_000


@dataclass(frozen=True, kw_only=True, slots=True)
class Price:
    """USD per million tokens; a missing cache price is approximated by the input price."""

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
    unknown_reasoning_turns: int = 0
    reasoning_cost_usd: float = 0.0
    unpriced_reasoning_turns: int = 0
    cost_usd: float = 0.0
    notional_usd: float = 0.0
    unpriced_turns: int = 0
    unpriced_model: str = ""
    incomplete_turns: int = 0

    def __add__(self, other: "UsageTotals") -> "UsageTotals":
        """Counters add up; unpriced_model keeps the first model seen without a price."""
        combined = {}
        for field in fields(self):
            left, right = getattr(self, field.name), getattr(other, field.name)
            combined[field.name] = (left or right) if isinstance(left, str) else left + right
        return UsageTotals(**combined)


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
    if turn_cost is None:
        turn_cost = usage.reported_cost_usd
    real = usage.billing != "subscription"
    unpriced = real and turn_cost is None
    price = prices.get(usage.model)
    return UsageTotals(
        turns=1,
        input_tokens=usage.input_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens or 0,
        unknown_reasoning_turns=int(usage.reasoning_tokens is None),
        reasoning_cost_usd=(usage.reasoning_tokens or 0) * price.output / PER_TOKENS
        if price
        else 0.0,
        unpriced_reasoning_turns=int(usage.reasoning_tokens is None or price is None),
        cost_usd=(turn_cost or 0.0) if real else 0.0,
        notional_usd=0.0 if real else (turn_cost or 0.0),
        unpriced_turns=int(unpriced),
        unpriced_model=usage.model if unpriced else "",
        incomplete_turns=int(usage.status != "complete"),
    )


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
    """Why a tree may start no new delegation: its real spend reached the limit, or is unknown."""
    if max_cost_usd is None:
        return None
    limit = f"{max_cost_usd:.2f}"
    if spent.cost_usd >= max_cost_usd:
        return Refusal(
            kind="budget_exceeded", fields={"spent": f"{spent.cost_usd:.2f}", "limit": limit}
        )
    if spent.unpriced_turns:
        return Refusal(
            kind="budget_unpriced", fields={"model": spent.unpriced_model, "limit": limit}
        )
    return None


def parse_prices(table: Mapping[str, Mapping[str, float]]) -> dict[str, Price]:
    """Prices keyed by model id, from a mapping of model id to rates."""
    from pydantic import TypeAdapter

    prices = TypeAdapter(dict[str, Price]).validate_python(table)
    for model, price in prices.items():
        for field in fields(price):
            value = getattr(price, field.name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{model}.{field.name}: {value}")
    return prices


def load_prices(path: Path) -> dict[str, Price]:
    """A local price file: one TOML table per model id with input, output and cache rates."""
    return parse_prices(tomllib.loads(path.read_text()))


def replace_snapshot(
    total: UsageTotals, previous: UsageTotals, current: UsageTotals
) -> UsageTotals:
    values = {}
    for field in fields(total):
        value = getattr(total, field.name)
        values[field.name] = (
            (getattr(current, field.name) or value)
            if isinstance(value, str)
            else value - getattr(previous, field.name) + getattr(current, field.name)
        )
    combined = UsageTotals(**values)
    return replace(combined, unpriced_model="") if not combined.unpriced_turns else combined


def reasoning_details(total: UsageTotals) -> dict[str, int | float | None]:
    known = not total.unknown_reasoning_turns
    return {
        "reasoning_tokens": total.reasoning_tokens if known else None,
        "reasoning_cost_usd": total.reasoning_cost_usd
        if not total.unpriced_reasoning_turns
        else None,
        "reasoning_output_share": (
            total.reasoning_tokens / total.output_tokens if known and total.output_tokens else None
        ),
    }
