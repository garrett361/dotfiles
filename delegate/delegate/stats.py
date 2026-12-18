"""Standard-library aggregates over the local output metrics files."""

import json
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict


class InvalidMetrics(ValueError):
    pass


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
    if not isinstance(row, dict):
        raise ValueError("record")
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


def read_output(root: Path) -> Iterable[dict[str, Any]]:
    for path in sorted((root / "output").glob("*.jsonl")):
        with path.open() as file:
            for number, line in enumerate(file, 1):
                try:
                    row = validate_output(json.loads(line))
                except (ValueError, TypeError, OverflowError) as error:
                    raise InvalidMetrics(f"{path}:{number}; invalid_record") from error
                if row["command"] != "hook" or row["chars"]:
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
