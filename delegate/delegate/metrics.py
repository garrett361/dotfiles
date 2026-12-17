"""Append-only task and turn measurements without conversation content."""

import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote

from delegate.config import Config
from delegate.model import TERMINAL, Task, Thread
from delegate.state_version import METRICS_VERSION
from delegate.store import Store, hostname, write_atomic
from delegate.types import Message, TaskId, ToolCall, TurnEnded, TurnStarted
from delegate.usage import PriceTable, cost


def metrics_dir(config: Config, state: Path, environ: Mapping[str, str]) -> Path:
    return Path(
        environ.get("DG_METRICS_DIR") or config.metrics_dir or state / "metrics"
    ).expanduser()


def timestamp(value: float) -> str:
    return (
        datetime.fromtimestamp(value, UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    )


def _host() -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", hostname())


def append(
    root: Path,
    kind: Literal["tasks", "turns", "output"],
    record: Mapping[str, object],
    *,
    now: float | None = None,
) -> None:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    folder = root / kind
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    day = datetime.fromtimestamp(time.time() if now is None else now, UTC).strftime("%Y-%m-%d")
    data = (json.dumps({"v": METRICS_VERSION, **record}, allow_nan=False) + "\n").encode()
    fd = os.open(folder / f"{_host()}-{day}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        if os.write(fd, data) != len(data):
            raise OSError("metrics_short_write")
    finally:
        os.close(fd)


def prune_metrics(
    root: Path,
    older_than_s: float,
    *,
    apply: bool = False,
    now: float | None = None,
) -> list[str]:
    """List or delete closed local dated metrics files wholly before the cutoff date."""
    ts = time.time() if now is None else now
    cutoff = datetime.fromtimestamp(ts - max(0.0, older_than_s), UTC).date()
    pattern = re.compile(rf"^{re.escape(_host())}-(\d{{4}}-\d{{2}}-\d{{2}})\.jsonl$")
    candidates: list[Path] = []
    for kind in ("tasks", "turns", "output"):
        for path in sorted((root / kind).glob("*.jsonl")):
            matched = pattern.match(path.name)
            if not matched:
                continue
            try:
                file_day = datetime.strptime(matched.group(1), "%Y-%m-%d").date()
            except ValueError:
                continue
            if file_day < cutoff:
                candidates.append(path)
    if apply:
        for path in candidates:
            path.unlink(missing_ok=True)
    return [str(path) for path in candidates]


def record_output(
    root: Path,
    *,
    surface: Literal["cli", "mcp", "internal"],
    kind: Literal["call", "brief", "discovery", "push"],
    command: str,
    chars: int,
    owner: str | None = None,
    session: str | None = None,
    task_id: str | None = None,
    outcome: Literal["ok", "error", "timeout", "refused"] | None = None,
    items: int | None = None,
    spilled: int | None = None,
    fmt: Literal["text", "json", "mcp"] | None = None,
) -> None:
    row: dict[str, object] = {
        "at": timestamp(time.time()),
        "surface": surface,
        "kind": kind,
        "command": command,
        "owner": owner,
        "session": session,
        "task_id": task_id,
        "chars": chars,
        "approx_tokens": math.ceil(chars / 4),
    }
    if outcome is not None:
        row["outcome"] = outcome
    if items is not None:
        row["items"] = items
    if spilled is not None:
        row["spilled"] = spilled
    if fmt is not None:
        row["format"] = fmt
    try:
        append(root, "output", row)
    except OSError:
        return


class Recorder:
    def __init__(
        self,
        root: Path,
        store: Store,
        thread: Thread,
        version: str | Callable[[], str],
        parent: str | None,
    ) -> None:
        self.root = root
        self.store = store
        self.thread = thread
        self.version = version
        self.parent = parent
        self.active: dict[str, tuple[TaskId, float, int, int]] = {}
        self.tasks: dict[TaskId, list[dict[str, Any]]] = {}
        self.written: set[TaskId] = set()

    def common(self, task: Task, started: float, ended: float) -> dict[str, Any]:
        if callable(self.version):
            self.version = self.version()
        thread = self.thread
        scratch = self.store.scratch(task.id)
        group = (
            unquote(scratch.parent.name)
            if scratch.is_relative_to((self.store.root / "groups").resolve())
            and scratch.name == task.id
            else None
        )
        return {
            "task_id": task.id,
            "thread_id": thread.id,
            "group": group,
            "parent_task_id": self.parent,
            "target": thread.target.name,
            "harness": thread.target.harness,
            "harness_version": self.version,
            "model": thread.usage_model or thread.target.model,
            "model_reported": None,
            "effort": thread.target.effort,
            "mode": thread.runtime_mode,
            "started_at": timestamp(started),
            "ended_at": timestamp(ended),
            "wall_s": max(0.0, ended - started),
            "outcome": task.status,
            "failure_kind": task.failure,
        }

    def record_brief(
        self,
        task_id: TaskId,
        chars: int,
        *,
        command: Literal["brief", "correction"] = "brief",
    ) -> None:
        record_output(
            self.root,
            surface="internal",
            kind="brief",
            command=command,
            chars=chars,
            owner=self.thread.owner.harness,
            session=self.thread.owner.session,
            task_id=task_id,
        )

    def record_push(
        self,
        chars: int,
        *,
        items: int,
        task_id: TaskId | None = None,
    ) -> None:
        record_output(
            self.root,
            surface="internal",
            kind="push",
            command="push",
            chars=chars,
            owner=self.thread.owner.harness,
            session=self.thread.owner.session,
            task_id=task_id,
            items=items,
        )

    def event(
        self,
        item: object,
        task_id: TaskId,
        now: float,
        prices: PriceTable,
    ) -> None:
        if isinstance(item, TurnStarted):
            self.active.setdefault(item.turn_id, (task_id, now, 0, 0))
        elif isinstance(item, (ToolCall, Message)):
            if item.turn_id in self.active:
                owner, started, calls, size = self.active[item.turn_id]
                self.active[item.turn_id] = (
                    owner,
                    started,
                    calls + int(isinstance(item, ToolCall)),
                    size + (len(item.text.encode()) if isinstance(item, Message) else 0),
                )
        elif isinstance(item, TurnEnded):
            task = self.store.task(task_id)
            owner, started, calls, size = self.active.pop(
                item.turn_id, (task_id, task.created, 0, 0)
            )
            usage = item.usage
            price = prices.get(usage.model) if usage else None
            turn_cost = cost(usage, prices) if usage else None
            if turn_cost is None and usage is not None:
                turn_cost = usage.reported_cost_usd
            row = self.common(task, started, now) | {
                "turn_id": item.turn_id,
                "outcome": item.outcome,
                "turns": 1,
                "tool_calls": calls,
                "result_bytes": size,
                "billing": usage.billing if usage else "unknown",
                "cost_usd": turn_cost,
                "reasoning_cost_usd": (
                    usage.reasoning_tokens * price.output / 1_000_000
                    if usage and usage.reasoning_tokens is not None and price
                    else None
                ),
            }
            for key in (
                "input_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "output_tokens",
                "reasoning_tokens",
            ):
                row[key] = getattr(usage, key) if usage else None
            if usage:
                row["model"] = usage.model
                row["model_reported"] = usage.model_reported
            append(self.root, "turns", row)
            self.tasks.setdefault(owner, []).append(row)

    def settled(self, task: Task, now: float, *, closing: bool = False) -> None:
        marker = self.store.task_dir(task.id) / "metrics.json"
        if task.status not in TERMINAL or task.id in self.written or marker.exists():
            return
        if not closing and any(owner == task.id for owner, *_ in self.active.values()):
            return
        turns = self.tasks.get(task.id, [])
        row = self.common(task, task.created, task.finished_at or now) | {
            "turns": len(turns),
            "tool_calls": sum(turn["tool_calls"] for turn in turns),
            "result_bytes": len((task.result or "").encode()),
            "billing": turns[-1]["billing"] if turns else "unknown",
            "model_reported": turns[-1]["model_reported"] if turns else None,
        }
        if turns:
            row["model"] = turns[-1]["model"]
        for key in (
            "input_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "output_tokens",
            "reasoning_tokens",
            "cost_usd",
            "reasoning_cost_usd",
        ):
            values = [turn[key] for turn in turns]
            row[key] = sum(values) if values and all(v is not None for v in values) else None
        append(self.root, "tasks", row)
        write_atomic(marker, json.dumps(row))
        self.written.add(task.id)
        self.tasks.pop(task.id, None)
