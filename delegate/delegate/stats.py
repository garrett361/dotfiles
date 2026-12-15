"""Standard-library aggregates over the local task metrics files."""

import json
import math
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

from delegate.state_version import METRICS_VERSION, UnsupportedVersion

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


class InvalidMetrics(ValueError):
    pass


def validate(row: object) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError("record")
    version = row.get("v")
    if type(version) is not int or version < 1:
        raise ValueError("v")
    if version > METRICS_VERSION:
        raise UnsupportedVersion(version, field="metrics.v", supported=METRICS_VERSION)
    for key in GROUP_KEYS:
        value = row.get(key)
        allowed = (str, int) if key == "effort" else (str,)
        if value is not None and type(value) not in allowed:
            raise ValueError(key)
    if row.get("outcome") not in ("completed", "failed", "cancelled", "interrupted"):
        raise ValueError("outcome")
    if row.get("billing") not in ("api", "metered", "subscription", "unknown"):
        raise ValueError("billing")
    for key in (*COUNTERS, "wall_s", "cost_usd"):
        value = row.get(key)
        if value is None and key not in ("wall_s", "turns", "tool_calls"):
            continue
        allowed = (int, float) if key in ("wall_s", "cost_usd", "reasoning_cost_usd") else (int,)
        if (
            not isinstance(value, (int, float))
            or type(value) not in allowed
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(key)
    ended = row.get("ended_at")
    if not isinstance(ended, str) or datetime.fromisoformat(ended).tzinfo is None:
        raise ValueError("ended_at")
    return row


def read(root: Path, since: datetime | None = None) -> Iterable[dict[str, Any]]:
    seen: set[str] = set()
    for path in sorted((root / "tasks").glob("*.jsonl")):
        with path.open() as file:
            for number, line in enumerate(file, 1):
                try:
                    row = validate(json.loads(line))
                except (ValueError, TypeError, OverflowError) as error:
                    raise InvalidMetrics(f"{path}:{number}; invalid_record") from error
                task_id = row.get("task_id")
                if isinstance(task_id, str):
                    if task_id in seen:
                        continue
                    seen.add(task_id)
                ended = datetime.fromisoformat(row["ended_at"])
                if since is None or ended.astimezone(UTC) >= since:
                    yield row


def total(rows: list[Mapping[str, Any]], key: str) -> int | float | None:
    """The sum over the rows that report key, or None when none of them do."""
    values = [value for row in rows if (value := row.get(key)) is not None]
    return sum(values) if values else None


def unknown(rows: list[Mapping[str, Any]], key: str) -> int:
    return sum(row.get(key) is None for row in rows)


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
        paired = [
            row
            for row in rows
            if row.get("reasoning_tokens") is not None and row.get("output_tokens") is not None
        ]
        reasoning, tokens = total(paired, "reasoning_tokens"), total(paired, "output_tokens")
        gaps = {key: unknown(rows, key) for key in COUNTERS}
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
                "unknown_tasks": {key: count for key, count in gaps.items() if count},
            }
        )
    return tuple(output)
