from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, TypeVar

from delegate.prompts.keys import PromptKey
from delegate.prompts.render import render, render_error, render_notice
from delegate.types import BadArguments, Refusal, ThreadId

if TYPE_CHECKING:
    import argparse
    from collections.abc import Coroutine, Mapping, Sequence
    from pathlib import Path

    from delegate.config import Config
    from delegate.harnesses.base import Harnesses
    from delegate.listing import Bucket
    from delegate.machine import Sent
    from delegate.model import Owner, Task, Thread
    from delegate.store import Store
    from delegate.types import Approval, NestedNotice, Question, TaskId
    from delegate.usage import UsageTotals

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_WAITING, EXIT_TIMEOUT, EXIT_REFUSED = range(6)
USAGE_KINDS = (
    "bad_arguments",
    "input_required",
    "invalid_choice",
    "group_unknown",
    "fields_unknown",
)
UNSETTLED = ("starting", "running")
Result = TypeVar("Result")


@dataclass(frozen=True, kw_only=True, slots=True)
class Outcome:
    """What one command prints: a JSON envelope and its plain-text form, and the exit code."""

    envelope: Mapping[str, object]
    text: str
    code: int = EXIT_OK
    raw: bool = False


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


def error_outcome(
    refusal: Refusal, prompts_dir: Path | None, next_command: str | None, *, wake: bool = False
) -> Outcome:
    text = render_error(refusal, audience_harness=None, prompts_dir=prompts_dir, wake=wake)
    after = text.next if next_command is None else next_command
    error = {"kind": refusal.kind, "message": text.message, "next": after}
    line = render(PromptKey.ERROR, audience_harness=None, prompts_dir=prompts_dir, **error)
    code = EXIT_USAGE if refusal.kind in USAGE_KINDS else EXIT_REFUSED
    return Outcome(envelope={"ok": False, "error": error}, text=line, code=code)


def say(ctx: Context, key: PromptKey, **fields: object) -> str:
    return render(key, audience_harness=None, prompts_dir=ctx.config.prompts_dir, **fields)


def task_json(task: Task, verbose: bool) -> dict[str, object]:
    from delegate.listing import TASK_METADATA, task_metadata
    from delegate.store import task_adapter

    exclude = {"thread_phase", "live_usage"} | TASK_METADATA
    if not verbose:
        exclude = exclude | {"usage"}
    data = task_adapter().dump_python(task, mode="json", exclude=exclude)
    if task.failure_detail is None:
        data.pop("failure_detail")
    if verbose:
        data.update(task_metadata(task))
    return data


def output_fields(args: argparse.Namespace) -> list[str] | None:
    keys = None if args.fields is None else args.fields.split(",")
    if keys is not None and not all(keys):
        raise BadArguments(args.fields)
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


def wakes(ctx: Context, owner: Owner | None) -> bool:
    from delegate.targets import orchestrator_caps

    caps = orchestrator_caps(owner, ctx.harnesses)
    return caps is not None and caps.can_receive_push


def wait_for(ctx: Context, owner: Owner | None, task_ids: Sequence[str]) -> str:
    from delegate.targets import orchestrator_caps, wait_command

    return wait_command(task_ids, orchestrator_caps(owner, ctx.harnesses), ctx.config)


def follow(
    ctx: Context, owner: Owner | None, tasks: Sequence[Task], notices: Sequence[NestedNotice] = ()
) -> str:
    """The next command after reading tasks: answer, wait, or retry a rejected result."""
    from delegate.types import Question

    for task in tasks:
        for request in task.pending:
            if isinstance(request, Question):
                return say(
                    ctx, PromptKey.NEXT_ANSWER, task_id=task.id, request_id=request.request_id
                )
            return say(ctx, PromptKey.NEXT_STATUS, task_id=task.id)
    for notice in notices:
        if notice.kind == "approval":
            return say(ctx, PromptKey.NEXT_STATUS, task_id=notice.task_id)
    unsettled = [task.id for task in tasks if task.status in UNSETTLED]
    if unsettled:
        return "" if wakes(ctx, owner) else wait_for(ctx, owner, [])
    rejected = [task.id for task in tasks if task.failure == "output_invalid"]
    if rejected:
        return say(ctx, PromptKey.NEXT_SEND, task_id=rejected[0])
    for task in tasks:
        if task.failure == "supervisor_lost":
            from delegate.targets import doctor_next

            return doctor_next(ctx.config, ctx.store.thread(task.thread_id).target.name)
    from delegate.listing import empty_result

    empty = [task.id for task in tasks if empty_result(ctx.store, task)]
    if empty:
        return say(ctx, PromptKey.NEXT_EARLIER, task_id=empty[0])
    return ""


def compact(count: int) -> str:
    for size, suffix in ((1_000_000, "M"), (1_000, "k")):
        if count >= size:
            return f"{count / size:.1f}{suffix}"
    return str(count)


def usage_field(ctx: Context, usage: UsageTotals) -> str:
    from delegate.prompts.render import cost_text

    tokens = compact(usage.input_tokens + usage.output_tokens)
    cost = cost_text(usage.cost_usd, usage.unpriced_turns > 0, 2)
    notional = cost_text(usage.notional_usd, usage.unpriced_turns > 0, 2)
    return say(ctx, PromptKey.TASK_USAGE, tokens=tokens, cost_usd=cost, notional_usd=notional)


def usage_row(ctx: Context, label: str, bucket: Bucket, width: int = 30) -> str:
    from delegate.prompts.render import cost_text
    from delegate.usage import reasoning_details

    usage = bucket.usage
    reasoning = reasoning_details(usage)
    flags = ""
    if usage.unpriced_turns or usage.incomplete_turns:
        flags = say(
            ctx,
            PromptKey.USAGE_FLAGS,
            unpriced=usage.unpriced_turns,
            incomplete=usage.incomplete_turns,
        )
    return say(
        ctx,
        PromptKey.USAGE_ROW,
        label=label.ljust(width),
        tasks=bucket.tasks,
        turns=usage.turns,
        input_tokens=usage.input_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=reasoning["reasoning_tokens"]
        if reasoning["reasoning_tokens"] is not None
        else "unknown",
        reasoning_cost_usd=(
            "unknown"
            if reasoning["reasoning_tokens"] is None
            else cost_text(usage.reasoning_cost_usd, bool(usage.unpriced_reasoning_turns))
        ),
        reasoning_output_share=(
            f"{reasoning['reasoning_output_share']:.1%}"
            if reasoning["reasoning_output_share"] is not None
            else "unknown"
        ),
        cost_usd=cost_text(usage.cost_usd, usage.unpriced_turns > 0),
        notional_usd=cost_text(usage.notional_usd, usage.unpriced_turns > 0),
        flags=flags,
    )


def bucket_json(bucket: Bucket) -> dict[str, object]:
    from delegate.usage import reasoning_details

    return {
        "harness": bucket.harness,
        "model": bucket.model,
        "tasks": bucket.tasks,
        **asdict(bucket.usage),
        **reasoning_details(bucket.usage),
    }


def explained(
    ctx: Context,
    owner: Owner | None,
    tasks: Sequence[Task],
    *,
    refer: bool = True,
    fields: Sequence[str] | None = None,
    pointers: Mapping[str, str] | None = None,
    verbose: bool = False,
    include_notes: bool = True,
) -> str:
    """The tasks as their reader gets them: results, open requests and rejected output."""
    from delegate.listing import empty_result, last_message_or_tool, task_metadata
    from delegate.prompts.render import fields_text, render_delivery

    ready = [task for task in tasks if task.status not in UNSETTLED or task.stall_at is not None]
    empty: dict[str, str] = {
        task.id: say(ctx, PromptKey.ACTIVITY, text=latest.text, age=age(latest.age_s))
        if (latest := last_message_or_tool(ctx.store.task_events(task))) is not None
        else say(ctx, PromptKey.ACTIVITY_NONE)
        for task in ready
        if empty_result(ctx.store, task)
    }
    parts = [
        render_delivery(
            ready,
            budget_bytes=ctx.config.limits.result_budget_bytes,
            audience_harness=owner.harness if owner else None,
            prompts_dir=ctx.config.prompts_dir,
            refer=refer,
            fields=fields,
            empty=empty,
            pointers=pointers,
            waiting=lambda task: ctx.store.delegated_running(task.thread_id),
            notes=ctx.store.latest_note if include_notes else None,
            verbose=verbose,
        )
    ]
    if verbose:
        parts.extend(f"{task.id} {fields_text(task_metadata(task))}" for task in tasks)
    for task in ready:
        if task.failure != "output_invalid" or (pointers and task.id in pointers):
            continue
        rejected = ctx.store.rejected(task.id)
        if rejected is not None:
            parts.append(
                say(
                    ctx,
                    PromptKey.OUTPUT_INVALID,
                    task_id=task.id,
                    output=rejected.get("output") or "",
                    problem=rejected.get("problem") or "",
                )
            )
    return "\n\n".join(part for part in parts if part)


def project_record(
    store: Store,
    task: Task,
    record: dict[str, object],
    fields: Sequence[str] | None = None,
) -> str:
    from delegate.listing import spill_payload
    from delegate.prompts.render import selected_fields

    data, text = task.result_json, task.result
    if task.failure == "output_invalid":
        data = store.rejected(task.id)
        record["rejected"] = data
    elif fields is not None:
        text = None
        data = selected_fields(task, fields) if data is not None else None
        record["fields"] = data
    pointer = spill_payload(store, task.id, text, data, fields)
    if fields is not None or pointer:
        record.pop("result", None)
        record.pop("result_json", None)
    if pointer:
        path, preview = pointer
        record.pop("fields", None)
        record.pop("rejected", None)
        record.update(result_path=path, preview=preview)
        return f"result_path={path}\n{preview}"
    return ""


def tasks_outcome(
    ctx: Context,
    owner: Owner | None,
    tasks: Sequence[Task],
    timed_out: bool,
    fields: Sequence[str] | None = None,
    verbose: bool = False,
    notices: Sequence[NestedNotice] | None = None,
) -> Outcome:
    from delegate.model import TERMINAL
    from delegate.tasks import delivered

    noticed = [
        render_notice(
            notice,
            audience_harness=owner.harness if owner else None,
            prompts_dir=ctx.config.prompts_dir,
        )
        for notice in notices or ()
    ]
    shown = [delivered(task) for task in tasks]
    records = [task_json(task, verbose) for task in shown]
    after = follow(ctx, owner, tasks, notices or ())
    envelope: dict[str, object] = {
        "ok": True,
        "tasks": records,
        "timed_out": timed_out,
        "next": after,
    }
    if notices is not None:
        envelope["notices"] = [asdict(notice) for notice in notices]
    pointers: dict[str, str] = {}
    for task, record in zip(shown, records, strict=True):
        if task.status not in TERMINAL:
            continue
        if pointer := project_record(ctx.store, task, record, fields):
            pointers[task.id] = pointer
    text = explained(ctx, owner, shown, fields=fields, pointers=pointers, verbose=verbose)
    text = "\n\n".join(part for part in (text, *noticed) if part)
    envelope["text"] = text
    lines = "\n\n".join(part for part in (text, after and f"next: {after}") if part)
    return Outcome(envelope=envelope, text=lines, code=exit_code(tasks, timed_out, notices or ()))


def request_json(request: Question | Approval) -> dict[str, object]:
    return {"kind": type(request).__name__.lower(), **asdict(request)}


def task_status(ctx: Context, task: Task) -> str:
    from delegate.listing import waiting_inputs

    inputs = waiting_inputs(ctx.store, task)
    if inputs:
        return say(ctx, PromptKey.WAITING_INPUTS, tasks=", ".join(inputs))
    if task.unsuccessful_inputs:
        return (
            task.status
            + " "
            + say(ctx, PromptKey.UNSUCCESSFUL_INPUTS, tasks=", ".join(task.unsuccessful_inputs))
        )
    return task.status


def reply_outcome(
    ctx: Context, owner: Owner | None, reply: Sent | Task | Refusal
) -> Outcome | Refusal:
    from delegate.machine import Sent
    from delegate.tasks import answered

    if isinstance(reply, Refusal):
        return reply
    if isinstance(reply, Sent):
        after = "" if wakes(ctx, owner) else wait_for(ctx, owner, [])
    else:
        after = follow(ctx, owner, [reply])
        if reply.status in UNSETTLED and wakes(ctx, owner):
            after = ""
    envelope, text = answered(reply, after)
    return Outcome(envelope=envelope, text=text)


def age(seconds: float) -> str:
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{int(seconds // size)}{unit}"
    return f"{int(seconds)}s"


def start_time(created: float, now: float) -> str:
    moment = time.localtime(created)
    pattern = "%H:%M" if moment[:3] == time.localtime(now)[:3] else "%b %d %H:%M"
    return time.strftime(pattern, moment)


def format_table(rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(line[index]) for line in rows) for index in range(len(rows[0]))]
    return [
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in rows
    ]


def omission_lines(omitted_history: int, overflow_actionable: int) -> list[str]:
    lines: list[str] = []
    if overflow_actionable:
        lines.append(f"+{overflow_actionable} actionable (dg ls --verbose)")
    if omitted_history:
        lines.append(f"+{omitted_history} omitted (dg ls --verbose)")
    return lines


def compact_json(envelope: Mapping[str, object]) -> str:
    return json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))


def emit(outcome: Outcome, as_json: bool) -> int:
    if as_json:
        print(compact_json(outcome.envelope))
    elif outcome.text:
        stream = sys.stdout if outcome.envelope.get("ok") else sys.stderr
        print(outcome.text, file=stream, end="" if outcome.raw else "\n")
    return outcome.code


def tree_lines(
    ctx: Context,
    entries: Sequence[tuple[Task, Thread]],
    visible: Mapping[TaskId, tuple[str, ...]],
    now: float,
) -> list[tuple[str, ...] | str]:
    from delegate.model import TERMINAL

    by_thread: dict[ThreadId, list[tuple[Task, tuple[str, ...] | None]]] = {}
    threads: dict[ThreadId, Thread] = {}
    for task, thread in entries:
        by_thread.setdefault(thread.id, []).append((task, visible.get(task.id)))
        threads[thread.id] = thread
    parent_of: dict[ThreadId, ThreadId | None] = {}
    for thread in threads.values():
        parent = thread.owner.parent_thread
        parent_of[thread.id] = parent if parent in threads and parent != thread.id else None
    verified: set[ThreadId] = set()
    for start in threads:
        if start in verified:
            continue
        path: list[ThreadId] = []
        index: dict[ThreadId, int] = {}
        node: ThreadId | None = start
        while node is not None and node not in verified:
            if node in index:
                cycle = path[index[node] :]
                newest = max(cycle, key=lambda member: (threads[member].created, member))
                parent_of[newest] = None
                break
            index[node] = len(path)
            path.append(node)
            node = parent_of[node]
        verified.update(path)
    children: dict[ThreadId, list[Thread]] = {}
    roots: list[Thread] = []
    for thread in threads.values():
        parent = parent_of[thread.id]
        if parent is not None:
            children.setdefault(parent, []).append(thread)
        else:
            roots.append(thread)
    roots.sort(key=lambda found: found.created, reverse=True)
    for found in children.values():
        found.sort(key=lambda child: child.created)

    output: list[tuple[str, ...] | str] = []

    def walk(thread: Thread, depth: int) -> tuple[int, int, float]:
        displayed = any(cell for _, cell in by_thread[thread.id])
        tokens = 0
        unsettled = 0
        latest = float("-inf")
        for task, cell in by_thread[thread.id]:
            if cell is not None:
                output.append(("  " * depth + cell[0], *cell[1:]))
            tokens += task.usage.input_tokens + task.usage.output_tokens
            unsettled += int(task.status not in TERMINAL)
            for moment in (task.last_event_at, task.finished_at, task.created):
                if moment is not None:
                    latest = max(latest, moment)
        for child in children.get(thread.id, []):
            child_tokens, child_unsettled, child_latest = walk(child, depth + int(displayed))
            tokens += child_tokens
            unsettled += child_unsettled
            latest = max(latest, child_latest)
        if displayed and thread.id in children:
            output.append(
                "  " * depth
                + say(
                    ctx,
                    PromptKey.LS_TOTALS,
                    tokens=compact(tokens),
                    unsettled=unsettled,
                    activity=age(now - latest),
                )
            )
        return tokens, unsettled, latest

    for root in roots:
        walk(root, 0)
    return output
