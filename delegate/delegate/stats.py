"""Standard-library aggregates over the local task metrics files."""

import json
import math
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any, TypedDict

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


def validate_version(row: object) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError("record")
    version = row.get("v")
    if type(version) is not int or version < 1:
        raise ValueError("v")
    if version > METRICS_VERSION:
        raise UnsupportedVersion(version, field="metrics.v", supported=METRICS_VERSION)
    return row


def validate(row: object) -> dict[str, Any]:
    row = validate_version(row)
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


def read_jsonl(
    folder: Path, validator: Callable[[object], dict[str, Any]]
) -> Iterable[dict[str, Any]]:
    for path in sorted(folder.glob("*.jsonl")):
        with path.open() as file:
            for number, line in enumerate(file, 1):
                try:
                    yield validator(json.loads(line))
                except (ValueError, TypeError, OverflowError) as error:
                    raise InvalidMetrics(f"{path}:{number}; invalid_record") from error


def read(root: Path, since: datetime | None = None) -> Iterable[dict[str, Any]]:
    seen: set[str] = set()
    for row in read_jsonl(root / "tasks", validate):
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


OUTPUT_SURFACES = ("cli", "mcp", "internal")
OUTPUT_KINDS = ("call", "brief", "discovery", "push")
OUTPUT_OUTCOMES = ("ok", "error", "timeout", "refused")
OUTPUT_FORMATS = ("text", "json", "mcp")


class OutputBucket(TypedDict):
    count: int
    chars: int
    approx_tokens: int


class CommandOutput(TypedDict):
    surface: str
    command: str
    calls: int
    chars: int
    approx_tokens: int
    mean_chars: int
    spilled_calls: int
    spilled_known: int


class OutputSummary(TypedDict):
    upper_bound: bool
    calls: int
    chars: int
    approx_tokens: int
    commands: list[CommandOutput]
    omitted_commands: int
    briefs: OutputBucket
    discovery: OutputBucket
    pushes: OutputBucket


def validate_output(row: object) -> dict[str, Any]:
    row = validate_version(row)
    if row.get("surface") not in OUTPUT_SURFACES:
        raise ValueError("surface")
    if row.get("kind") not in OUTPUT_KINDS:
        raise ValueError("kind")
    if not isinstance(row.get("command"), str) or not row["command"]:
        raise ValueError("command")
    for key in ("chars", "approx_tokens"):
        value = row.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(key)
    for key in ("items", "spilled"):
        value = row.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(key)
    outcome = row.get("outcome")
    if outcome is not None and outcome not in OUTPUT_OUTCOMES:
        raise ValueError("outcome")
    fmt = row.get("format")
    if fmt is not None and fmt not in OUTPUT_FORMATS:
        raise ValueError("format")
    at = row.get("at")
    if not isinstance(at, str) or datetime.fromisoformat(at).tzinfo is None:
        raise ValueError("at")
    return row


def read_output(root: Path, since: datetime | None = None) -> Iterable[dict[str, Any]]:
    for row in read_jsonl(root / "output", validate_output):
        if row["command"] == "hook" and row["chars"] == 0:
            continue
        at = datetime.fromisoformat(row["at"])
        if since is None or at.astimezone(UTC) >= since:
            yield row


def _bucket(totals: list[int]) -> OutputBucket:
    return OutputBucket(count=totals[0], chars=totals[1], approx_tokens=totals[2])


def aggregate_output(
    records: Iterable[Mapping[str, Any]],
    *,
    owner: str | None = None,
    session: str | None = None,
    limit: int | None = None,
) -> OutputSummary:
    by_command: dict[tuple[str, str], list[int]] = {}
    kinds = {kind: [0, 0, 0] for kind in OUTPUT_KINDS}
    for row in records:
        if row["command"] == "hook" and row["chars"] == 0:
            continue
        if owner is not None and row.get("owner") != owner:
            continue
        if session is not None and row.get("session") != session:
            continue
        bucket = kinds[row["kind"]]
        bucket[0] += 1
        bucket[1] += row["chars"]
        bucket[2] += row["approx_tokens"]
        if row["kind"] == "call":
            cmd = by_command.setdefault((row["surface"], row["command"]), [0, 0, 0, 0, 0])
            cmd[0] += 1
            cmd[1] += row["chars"]
            cmd[2] += row["approx_tokens"]
            spilled = row.get("spilled")
            if spilled is not None:
                cmd[4] += 1
                if spilled > 0:
                    cmd[3] += 1
    all_commands = [
        CommandOutput(
            surface=surface,
            command=command,
            calls=calls,
            chars=chars,
            approx_tokens=tokens,
            mean_chars=round(chars / calls),
            spilled_calls=spilled_calls,
            spilled_known=spilled_known,
        )
        for (surface, command), (calls, chars, tokens, spilled_calls, spilled_known) in sorted(
            by_command.items(), key=lambda item: (-item[1][1], item[0])
        )
    ]
    shown = all_commands[:limit]
    return OutputSummary(
        upper_bound=True,
        calls=kinds["call"][0],
        chars=kinds["call"][1],
        approx_tokens=kinds["call"][2],
        commands=shown,
        omitted_commands=len(all_commands) - len(shown),
        briefs=_bucket(kinds["brief"]),
        discovery=_bucket(kinds["discovery"]),
        pushes=_bucket(kinds["push"]),
    )


def export_metrics(root: Path, since: datetime | None = None) -> dict[str, Any]:
    """Aggregate-only daily export with allowlisted dimensions and no private identifiers."""
    task_groups: dict[tuple[object, ...], list[Mapping[str, Any]]] = {}
    for row in read(root, since):
        day = datetime.fromisoformat(row["ended_at"]).astimezone(UTC).strftime("%Y-%m-%d")
        key = (day, row.get("outcome"), row.get("billing"))
        task_groups.setdefault(key, []).append(row)
    tasks_out = [
        {
            "day": day,
            "outcome": outcome,
            "billing": billing,
            "count": len(rows),
            "median_wall_s": median(row["wall_s"] for row in rows),
            "turns": total(rows, "turns"),
            "tool_calls": total(rows, "tool_calls"),
            "input_tokens": total(rows, "input_tokens"),
            "output_tokens": total(rows, "output_tokens"),
            "reasoning_tokens": total(rows, "reasoning_tokens"),
        }
        for (day, outcome, billing), rows in sorted(
            task_groups.items(), key=lambda item: repr(item[0])
        )
    ]
    output_groups: dict[tuple[object, ...], list[Mapping[str, Any]]] = {}
    for row in read_output(root, since):
        day = datetime.fromisoformat(row["at"]).astimezone(UTC).strftime("%Y-%m-%d")
        key = (
            day,
            row["surface"],
            row["kind"],
            row["command"],
            row.get("outcome"),
            row.get("format"),
        )
        output_groups.setdefault(key, []).append(row)
    output_out = [
        {
            "day": day,
            "surface": surface,
            "kind": kind,
            "command": command,
            "outcome": outcome,
            "format": fmt,
            "calls": len(rows),
            "chars": sum(row["chars"] for row in rows),
            "approx_tokens": sum(row["approx_tokens"] for row in rows),
            "items": total(rows, "items"),
            "spilled_calls": sum((row.get("spilled") or 0) > 0 for row in rows),
            "spilled_known": sum(row.get("spilled") is not None for row in rows),
            "spilled_items": total(rows, "spilled"),
        }
        for (day, surface, kind, command, outcome, fmt), rows in sorted(
            output_groups.items(), key=lambda item: repr(item[0])
        )
    ]
    return {"v": 1, "tasks": tasks_out, "output": output_out}
