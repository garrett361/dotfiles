from __future__ import annotations

import json
import shlex
import sys
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, TypeVar

from delegate.prompts.render import render_error
from delegate.types import BadArguments, Refusal

if TYPE_CHECKING:
    import argparse
    from collections.abc import Coroutine, Mapping, Sequence
    from pathlib import Path

    from delegate.config import Config, ConfigIssue
    from delegate.harnesses.base import Harnesses
    from delegate.machine import Sent
    from delegate.model import Task
    from delegate.store import Store
    from delegate.types import Approval, NestedNotice, Question

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_WAITING, EXIT_TIMEOUT, EXIT_REFUSED = range(6)
USAGE_KINDS = (
    "bad_arguments",
    "input_required",
    "invalid_choice",
    "group_unknown",
)
UNSETTLED = ("starting", "running")
Result = TypeVar("Result")


@dataclass(frozen=True, kw_only=True, slots=True)
class Outcome:
    records: tuple[Mapping[str, object], ...] = ()
    refusals: tuple[Mapping[str, object], ...] = ()
    code: int = EXIT_OK


def run(awaitable: Coroutine[object, object, Result]) -> Result:
    """Run one operation to completion; dg --help never loads asyncio."""
    import asyncio

    return asyncio.run(awaitable)


@dataclass(frozen=True, kw_only=True, slots=True)
class Context:
    """What every command reads: environment, config, store and harnesses."""

    environ: Mapping[str, str]
    config: Config
    store: Store
    harnesses: Harnesses
    issues: tuple[ConfigIssue, ...] = ()


def error_outcome(
    refusal: Refusal, next_command: str | None = None, *, subject: str | None = None
) -> Outcome:
    text = render_error(refusal, audience_harness=None)
    keys = (
        "subject",
        "given",
        "task_id",
        "worker_id",
        "thread_id",
        "target",
        "route",
        "path",
        "group",
        "runtime_dir",
        "request_id",
    )
    if subject is None:
        subject = next((refusal.fields[k] for k in keys if k in refusal.fields), None)
    if refusal.kind == "bad_arguments" and str(refusal.fields["detail"]).startswith("--"):
        subject = refusal.fields["detail"].partition("=")[0].split()[0]
    error = {
        "kind": refusal.kind,
        "subject": subject,
        "message": text.message,
        "next": next_command or text.next,
    }
    return Outcome(
        refusals=(error,), code=EXIT_USAGE if refusal.kind in USAGE_KINDS else EXIT_REFUSED
    )


def batch(
    records: Sequence[Mapping[str, object]], errors: Sequence[Refusal], code: int = EXIT_OK
) -> Outcome:
    return Outcome(
        records=tuple(records),
        refusals=tuple(error_outcome(error).refusals[0] for error in errors),
        code=EXIT_REFUSED if errors else code,
    )


def output_fields(args: argparse.Namespace) -> list[str] | None:
    keys = None if args.fields is None else args.fields.split(",")
    if keys is not None and (not all(keys) or len(set(keys)) != len(keys)):
        raise BadArguments(f"--fields={args.fields}")
    return keys


def exit_code(tasks: Sequence[Task], timed_out: bool, notices: Sequence[NestedNotice] = ()) -> int:
    statuses = {task.status for task in tasks}
    if "waiting" in statuses or any(notice.kind == "approval" for notice in notices):
        return EXIT_WAITING
    if timed_out:
        return EXIT_TIMEOUT
    if statuses - {"completed", *UNSETTLED}:
        return EXIT_FAILED
    return EXIT_OK


def reply_outcome(reply: Sent | Task | Refusal) -> Outcome | Refusal:
    from delegate.machine import Sent

    if isinstance(reply, Refusal):
        return reply
    if isinstance(reply, Sent):
        return Outcome(records=({"task_id": reply.task_id, "outcome": reply.outcome},))
    return Outcome(records=({"task_id": reply.id, "status": reply.status},))


def cell(value: object) -> str:
    if value is None:
        return r"\N"
    if isinstance(value, str):
        return (
            value.replace("\\", "\\\\")
            .replace("\t", r"\t")
            .replace("\r", r"\r")
            .replace("\n", r"\n")
        )
    return json.dumps(value, allow_nan=False)


def encode(record: Mapping[str, object], as_json: bool) -> str:
    from delegate.store import json_text

    return json_text(record) if as_json else "\t".join(map(cell, record.values()))


def emit(outcome: Outcome, as_json: bool, config_dir: Path | None = None) -> int:
    for record in outcome.records:
        print(encode(record, as_json))
    for refusal in outcome.refusals:
        if config_dir is not None:
            command = str(refusal["next"]).replace(
                "dg ", f"dg --config-dir {shlex.quote(str(config_dir))} ", 1
            )
            refusal = {**refusal, "next": command}
        print(encode(refusal, as_json), file=sys.stderr)
    return outcome.code


def observation(
    kind: str,
    task_id: str | None = None,
    status: str | None = None,
    path: str | None = None,
    request_id: str | None = None,
    parent: str | None = None,
) -> dict[str, object]:
    return {
        "kind": kind,
        "task_id": task_id,
        "status": status,
        "parent_worker_id": parent,
        "request_id": request_id,
        "path": path,
    }


def request_path(store: Store, task: Task, request: Approval | Question) -> str:
    from delegate.types import Approval

    data = asdict(request)
    data.pop("request_id")
    for action in ("approve", "deny") if isinstance(request, Approval) else ("answer",):
        data[action] = shlex.join(["dg", action, task.thread_id, f"--request={request.request_id}"])
    return store.view(task, data)


def silence(task: Task, now: float) -> int:
    return max(
        0, int(now - (task.last_event_at if task.last_event_at is not None else task.created))
    )


def stall_path(store: Store, task: Task) -> str:
    from delegate.store import json_text, publish

    now = task.stall_at
    assert now is not None
    path = store.view_path(task, f"stall:{float(now)}")
    if path.is_file() and not path.is_symlink():
        return str(path.absolute())
    dependencies = [
        {"task_id": child.id, "age_s": silence(child, now)}
        for child in sorted(store.delegated_running(task.thread_id), key=lambda child: child.id)
    ]
    return publish(path, json_text({"silent_s": silence(task, now), "waiting_on": dependencies}))


def observations(
    store: Store, task: Task, fields: Sequence[str] | None = None
) -> tuple[Mapping[str, object], ...]:
    from delegate.model import TERMINAL
    from delegate.types import Approval

    if task.status in TERMINAL:
        return (observation("result", task.id, task.status, store.result_path(task, fields)),)
    if task.status == "waiting":
        return tuple(
            observation(
                "approval" if isinstance(request, Approval) else "question",
                task.id,
                task.status,
                request_path(store, task, request),
                request.request_id,
            )
            for request in task.pending
        )
    if task.status == "running" and task.stall_at is not None:
        return (observation("stall", task.id, task.status, stall_path(store, task)),)
    data = {
        "target": store.thread(task.thread_id).target.name,
        "title": task.title,
        "created_at": task.created,
        "activity": activity(store.task_events(task)),
    }
    return (observation("state", task.id, task.status, store.view(task, data)),)


ACTIVITY_KINDS = {
    "TurnStarted": "started",
    "Message": "message",
    "ToolCall": "tool",
    "UsageUpdated": "usage",
    "Question": "question",
    "Approval": "approval",
}


def activity(events: Sequence[Mapping]) -> dict[str, object] | None:
    for event in reversed(events):
        if kind := ACTIVITY_KINDS.get(event["type"]):
            text = (
                f"{event['name']}: {event['summary']}"
                if kind == "tool"
                else event.get("text", event.get("action", kind))
            )
            return {"kind": kind, "text": text, "at": event["at"]}
    return None


def push_text(store: Store, tasks: Sequence[Task]) -> str:
    return "".join(
        encode(record, False) + "\n" for task in tasks for record in observations(store, task)
    )
