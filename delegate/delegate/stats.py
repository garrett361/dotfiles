"""Standard-library aggregates over the local task metrics files."""

import json
import math
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

GROUP_KEYS = ("harness", "model", "effort", "target", "outcome")
COUNTERS = (
    "turns",
    "tool_calls",
    "input_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "output_tokens",
    "reasoning_tokens",
    "reasoning_cost_usd",
)


def read(root: Path, since: datetime | None = None) -> Iterable[dict[str, Any]]:
    for path in sorted((root / "tasks").glob("*.jsonl")):
        with path.open() as file:
            for line in file:
                row = json.loads(line)
                ended = datetime.fromisoformat(row["ended_at"])
                if since is None or ended.astimezone(UTC) >= since:
                    yield row


def total(rows: list[Mapping[str, Any]], key: str) -> int | float | None:
    values = [row.get(key) for row in rows]
    return (
        sum(value for value in values if value is not None)
        if all(value is not None for value in values)
        else None
    )


def aggregate(
    records: Iterable[Mapping[str, Any]], by: tuple[str, ...]
) -> tuple[dict[str, Any], ...]:
    groups: dict[tuple[object, ...], list[Mapping[str, Any]]] = {}
    for record in records:
        groups.setdefault(tuple(record.get(key) for key in by), []).append(record)
    if not groups and not by:
        groups[()] = []
    output = []
    for values, rows in sorted(groups.items(), key=lambda item: repr(item[0])):
        walls = sorted(row["wall_s"] for row in rows)
        counts = {key: total(rows, key) for key in COUNTERS}
        reasoning, tokens = counts["reasoning_tokens"], counts["output_tokens"]
        output.append(
            dict(zip(by, values, strict=True))
            | counts
            | {
                "count": len(rows),
                "success_rate": sum(row["outcome"] == "completed" for row in rows) / len(rows)
                if rows
                else None,
                "median_wall_s": median(walls) if walls else None,
                "p90_wall_s": walls[math.ceil(0.9 * len(walls)) - 1] if walls else None,
                "cost_usd": total(
                    [row for row in rows if row["billing"] != "subscription"], "cost_usd"
                ),
                "notional_usd": total(
                    [row for row in rows if row["billing"] == "subscription"], "cost_usd"
                ),
                "reasoning_output_share": reasoning / tokens
                if reasoning is not None and tokens
                else None,
            }
        )
    return tuple(output)
