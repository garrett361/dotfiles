"""One per thread: the I/O shell around step()."""

import asyncio
import contextlib
import fcntl
import gc
import itertools
import json
import os
import signal
import time
import traceback
import tracemalloc
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, assert_never, get_args

from delegate.config import Config
from delegate.control import (
    CancelRequest,
    CloseRequest,
    NoteRequest,
    ReownRequest,
    ReplyRequest,
    Request,
    Response,
    SendRequest,
    Unreachable,
    WaitRequest,
    WatchRequest,
    build_id,
    call,
    replay_send,
    serve,
    socket_path,
)
from delegate.env import worker_env
from delegate.harnesses.base import Harnesses, Session, SessionSpec, WorkerRole
from delegate.machine import (
    BEST_EFFORT,
    AddNote,
    AnswerCaller,
    CancelCmd,
    Caps,
    Check,
    Close,
    CloseCmd,
    Deadline,
    DependenciesReady,
    Effect,
    EffectFailed,
    IdleTick,
    Input,
    Interrupt,
    NoteCmd,
    Notify,
    Open,
    OutputChecked,
    OwnerGone,
    Prompt,
    Push,
    Queued,
    Record,
    Reown,
    ReownCmd,
    ReplyCmd,
    Respond,
    SendCmd,
    Sent,
    SessionOpened,
    Steer,
    ThreadState,
    WaitCmd,
    WaitGone,
    WatchCmd,
    initial_state,
    lost,
    step,
    usage_event,
)
from delegate.metrics import Recorder, metrics_dir
from delegate.model import TERMINAL, Task, Thread
from delegate.owner import gone, may_decide
from delegate.procs import descendants, enable_subreaper, reap, reap_adopted, stop
from delegate.prompts.keys import PromptKey
from delegate.prompts.render import SEPARATOR, render, render_delivery
from delegate.routes.base import Route
from delegate.store import Store, is_running, owner_key, proc_ref, provably_dead, write_atomic
from delegate.types import (
    Answer,
    CallId,
    Decision,
    Event,
    HarnessError,
    HarnessFailed,
    Note,
    Refusal,
    Reply,
    Send,
    SendReserved,
    TaskId,
    ThreadId,
    TurnEnded,
    TurnStarted,
    UsageUpdated,
)
from delegate.usage import Price

EFFECT_TIMEOUT_S = 10.0
OPEN_TIMEOUT_S = 60.0
TICKS_PER_CLOSE = 10
COLLECTION_TURNS = 256
TICK_RANGE_S = (0.05, 30.0)
READY = b"ready\n"
SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
EVENT_TYPES = get_args(Event)
OBJECT = {"type": "object"}
LOG_FILE = "supervisor.log"
LOCK_FILE = "supervisor.lock"


@dataclass(frozen=True, kw_only=True, slots=True)
class Deps:
    """Everything a supervisor reaches outside step(), built by the registry or a test."""

    store: Store
    config: Config
    harnesses: Harnesses
    routes: Mapping[str, Route]
    environ: Mapping[str, str] = field(repr=False)
    clock: Callable[[], float] = time.time
    tick_s: float | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Live:
    session: Session
    stack: AsyncExitStack
    pump: "asyncio.Task[None]"


class Undelivered(Exception):
    """A notification found no attached waiter, or a reducer consumes the result."""


def response(answer: Sent | Task | Refusal) -> Response:
    match answer:
        case Sent():
            return Response(sent=answer)
        case Task():
            return Response(task=answer)
        case Refusal():
            return Response(refusal=answer)
        case _:
            assert_never(answer)


def daemons(deps: Deps) -> Callable[[Sequence[str]], bool]:
    """A predicate for a shared service a harness's orchestrator keeps outside its client."""
    return lambda argv: any(
        harness.orchestrator.daemon(argv) for harness in deps.harnesses.values()
    )


def unfenced(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        stripped = stripped.split("\n", 1)[-1].rsplit("```", 1)[0]
    return stripped.strip()


def open_failure(
    worker: WorkerRole, harness: str, prompts_dir: Path | None, error: BaseException
) -> BaseException:
    """An open failure with the harness's cleanup note when a session may remain."""
    if (
        not isinstance(error, HarnessError)
        or not worker.sessions_outlive_client
        or error.kind == "not_installed"
    ):
        return error
    note = render(PromptKey.STRAY_SESSION, audience_harness=harness, prompts_dir=prompts_dir)
    return HarnessError(error.kind, SEPARATOR.join(part for part in (error.detail, note) if part))


def check_output(schema: Mapping[str, object], text: str | None) -> tuple[dict | None, str]:
    """The result as a JSON object, or None and what is wrong with it."""
    from jsonschema import Draft202012Validator

    try:
        value = json.loads(unfenced(text or ""))
    except json.JSONDecodeError as error:
        return None, str(error)
    problems = [
        *Draft202012Validator(OBJECT).iter_errors(value),
        *Draft202012Validator(schema).iter_errors(value),
    ]
    if problems or not isinstance(value, dict):
        return None, "\n".join(problem.message for problem in problems)
    return value, ""


class Shell:
    """The supervisor's I/O: it feeds inputs to step() and carries out the effects."""

    def __init__(
        self,
        thread: Thread,
        deps: Deps,
        group: asyncio.TaskGroup,
        log: IO[str],
        *,
        own_process: bool = False,
    ) -> None:
        self.thread = thread
        self.own_process = own_process
        self.deps = deps
        self.store = deps.store
        self.group = group
        self.log = log
        self.worker = deps.harnesses[thread.target.harness].worker
        self.inputs: asyncio.Queue[Input] = asyncio.Queue()
        self.backlog: deque[Input] = deque()
        self.calls: dict[CallId, asyncio.Future[Response]] = {}
        self.ids = itertools.count(1)
        self.finished_turns = 0
        self.plan_state = ()
        self.live: Live | None = None
        self.dependencies: asyncio.Task[None] | None = None
        self.task_id: TaskId = TaskId("")
        self.scratch_task_id: TaskId | None = None
        self.group_scratch = False
        self.grouped = False
        self.resumable = True
        self.has_schema = False
        self.turn_tasks: dict[str, TaskId] = {}
        for event in self.store.thread_events(thread.id):
            if event["type"] == "TurnStarted" and event.get("task_id") is not None:
                self.turn_tasks[event["turn_id"]] = TaskId(event["task_id"])
            elif event["type"] == "TurnEnded":
                self.turn_tasks.pop(event["turn_id"], None)
        self.can_push = self.owner_can_push()
        self.prices: dict[str, Price] = {}
        self.pricing = group.create_task(self.load_prices())
        self.resuming = group.create_task(self.load_resumable())
        self.metrics = Recorder(
            metrics_dir(deps.config, self.store.root, deps.environ),
            self.store,
            thread,
            self.harness_version,
            deps.environ.get("DG_TASK_ID"),
        )

    def harness_version(self) -> str:
        return self.deps.harnesses[self.thread.target.harness].version()

    def owner_can_push(self) -> bool:
        owner = self.thread.owner
        harness = self.deps.harnesses.get(owner.harness or "")
        if harness is None or owner.parent_thread is not None:
            return False
        return harness.orchestrator.capabilities(harness.version()).can_receive_push

    async def load_prices(self) -> None:
        self.prices = await asyncio.to_thread(self.model_prices)

    async def load_resumable(self) -> None:
        try:
            self.resumable = await asyncio.to_thread(self.worker_resumes)
        except Exception as error:
            self.failure(error)

    def worker_resumes(self) -> bool:
        return self.worker.capabilities(self.harness_version()).can_resume

    def model_prices(self) -> dict[str, Price]:
        route = self.deps.routes.get(self.thread.target.route)
        if route is None:
            return {}
        models = self.worker.list_models(route.env(self.thread.target))
        return {
            model.id: model.price for model in models if model.price is not None
        } | route.prices()

    def caps(self) -> Caps:
        live = self.live
        return Caps(
            can_steer=live is not None and live.session.steering is not None,
            can_push=self.can_push,
            completion_ready=self.can_push
            and self.deps.harnesses[self.thread.owner.harness or ""].orchestrator.push_ready(
                self.thread.owner
            ),
            batch_push=bool(
                (orchestrator := self.deps.harnesses.get(self.thread.owner.harness or ""))
                and orchestrator.orchestrator.batch_completions
            ),
            has_schema=self.has_schema,
            idle_close_s=self.thread.limits.idle_close_s,
            stall_s=self.thread.target.stall_s
            if self.thread.target.stall_s is not None
            else self.thread.limits.stall_s,
            prices=self.prices,
            now=self.deps.clock(),
            resumable=self.resumable,
            reopens_per_task=self.grouped or self.worker.scratch_roots_at_open,
        )

    def note(self, event: str, **fields: object) -> None:
        pairs = [f"{key}={value}" for key, value in fields.items()]
        self.log.write(" ".join([f"{self.deps.clock():.3f}", event, *pairs]) + "\n")
        self.log.flush()

    def failure(self, error: BaseException) -> None:
        if isinstance(error, BaseExceptionGroup):
            for inner in error.exceptions:
                self.failure(inner)
            return
        frames = traceback.extract_tb(error.__traceback__)
        where = ",".join(f"{Path(frame.filename).name}:{frame.lineno}" for frame in frames[-4:])
        self.note("error", type=type(error).__name__, at=where)

    async def run(self, state: ThreadState) -> ThreadState:
        """Feed inputs to step() until the thread ends and its failures are stepped."""
        while state.phase != "ended" or self.backlog:
            remaining = None
            if state.task.status not in TERMINAL and state.task.timeout_s is not None:
                remaining = max(0, state.task.created + state.task.timeout_s - self.deps.clock())
            if remaining == 0 and not (self.backlog and isinstance(self.backlog[0], EffectFailed)):
                item = Deadline()
            elif self.backlog:
                item = self.backlog.popleft()
            else:
                try:
                    item = await asyncio.wait_for(self.inputs.get(), remaining)
                except TimeoutError:
                    item = Deadline()
            if self.live is not None and self.live.session.plan_state != self.plan_state:
                self.plan_state = self.live.session.plan_state
                self.store.save_plan(self.thread.target.harness, self.plan_state, self.deps.clock())
            if isinstance(item, IdleTick) and self.own_process:
                self.reap_orphans()
            if isinstance(item, IdleTick) and state.task.status == "starting" and state.task.after:
                continue
            if isinstance(item, OwnerGone) and is_running(self.thread.owner.proc):
                continue
            if isinstance(item, (WaitCmd, WatchCmd)) and item.task_id != state.task.id:
                item = replace(item, known=self.store.task(item.task_id))
            if isinstance(item, EVENT_TYPES):
                turn_id = getattr(item, "turn_id", None)
                if isinstance(item, TurnStarted):
                    self.turn_tasks.setdefault(item.turn_id, state.task.id)
                self.store.append_event(
                    self.thread.id, item, self.turn_tasks.get(turn_id, state.task.id)
                )
            self.measure(item, state.task.id)
            if isinstance(item, TurnEnded):
                self.finished_turns += 1
                if self.finished_turns % COLLECTION_TURNS == 0:
                    gc.collect()
                if tracemalloc.is_tracing() and (self.finished_turns - 1) % 100 == 0:
                    gc.collect()
                    self.note(
                        "memory",
                        turns=self.finished_turns,
                        python_live_bytes=tracemalloc.get_traced_memory()[0],
                    )
                if self.reconcile_late_turn(item, state.task.id):
                    continue
            if (
                isinstance(item, SendCmd)
                and item.receipt
                and (prior := replay_send(self.store, self.thread.id, item.receipt))
            ):
                self.answer(item.call, response(prior))
                continue
            if isinstance(item, SendCmd) and item.delivery == "queue":
                if state.phase == "closed" or self.grouped or self.worker.scratch_roots_at_open:
                    await self.resuming
                item = replace(item, new_task_id=self.store.unused_task_id())
            previous = state
            state, effects = step(state, item, self.caps())
            if self.dependencies is not None and state.phase != "dependencies":
                self.dependencies.cancel()
                self.dependencies = None
            self.note(
                "step",
                input=type(item).__name__,
                phase=state.phase,
                status=state.task.status,
                effects=",".join(type(effect).__name__ for effect in effects) or "-",
            )
            failures: list[EffectFailed] = []
            for effect in effects:
                budget = OPEN_TIMEOUT_S if isinstance(effect, Open) else EFFECT_TIMEOUT_S
                try:
                    async with asyncio.timeout(budget):
                        await self.carry_out(effect, state, item)
                        if isinstance(effect, Interrupt) and state.phase != "ended":
                            await self.drain_turn(previous)
                except Exception as error:
                    if isinstance(effect, Interrupt) and state.phase != "ended":
                        try:
                            async with asyncio.timeout(EFFECT_TIMEOUT_S):
                                await self.close()
                        except Exception as close_error:
                            self.failure(close_error)
                        while not self.inputs.empty():
                            pending = self.inputs.get_nowait()
                            if not isinstance(pending, Event):
                                self.backlog.append(pending)
                    self.failure(error)
                    failed = EffectFailed.from_error(effect, error)
                    if isinstance(item, SendCmd) and item.receipt and isinstance(effect, Record):
                        failures.append(replace(failed, unaccepted=(previous, item)))
                        break
                    failures.append(failed)
                    if not isinstance(effect, BEST_EFFORT):
                        break
            self.backlog.extendleft(reversed(failures))
            self.measure_settled(state.task)
        return state

    def reap_orphans(self) -> None:
        live = self.live.session.pids if self.live is not None else ()
        try:
            reap_adopted([*live, *(proc.pid for proc in self.store.procs(self.thread.id))])
        except Exception as error:
            self.failure(error)

    def measure(self, item: Input, task_id: TaskId) -> None:
        try:
            self.metrics.event(
                item,
                self.turn_tasks.get(getattr(item, "turn_id", None), task_id),
                self.deps.clock(),
                self.prices,
            )
        except Exception as error:
            self.failure(error)

    def measure_settled(self, task: Task, *, closing: bool = False) -> None:
        try:
            self.metrics.settled(task, self.deps.clock(), closing=closing)
        except Exception as error:
            self.failure(error)

    def follow(self, task_id: TaskId) -> None:
        if task_id != self.task_id:
            self.task_id = task_id
            self.has_schema = self.store.schema(task_id) is not None
            self.grouped = self.group_folder(task_id) is not None
            alias = self.store.thread_dir(self.thread.id) / "scratch"
            pending = alias.with_suffix(".next")
            pending.unlink(missing_ok=True)
            pending.symlink_to(self.store.scratch(task_id).resolve(), target_is_directory=True)
            os.replace(pending, alias)

    def check(self, task_id: TaskId, text: str | None) -> None:
        """Validate a schema task's last message and feed step() the verdict."""
        value, problem = check_output(self.store.schema(task_id) or {}, text)
        if value is not None:
            self.backlog.append(OutputChecked(value=value))
            return
        self.store.reject(task_id, text, problem)
        self.backlog.append(OutputChecked(problem=problem))

    def session(self) -> Session:
        if self.live is None:
            raise HarnessError("crashed")
        return self.live.session

    async def carry_out(self, effect: Effect, state: ThreadState, item: Input) -> None:
        match effect:
            case Reown(thread=thread):
                self.thread = replace(thread, native_id=self.thread.native_id)
                self.metrics.thread = self.thread
                self.store.save(self.thread)
                self.can_push = self.owner_can_push()
            case Open(text=text):
                await self.open(state.task.id)
                self.backlog.append(SessionOpened(text=text))
            case Prompt(text=text):
                if self.live is None or (
                    (self.group_scratch or self.worker.scratch_roots_at_open)
                    and (self.scratch_task_id != state.task.id)
                ):
                    await self.close()
                    await self.open(state.task.id)
                await self.session().prompt(text, self.store.schema(state.task.id))
                self.metrics.record_brief(state.task.id, len(text))
            case Steer(send=send, turn_id=turn_id):
                steering = self.session().steering
                if steering is None:
                    raise HarnessError("steer_rejected")
                if send.receipt:
                    reserved = SendReserved(receipt=send.receipt, delivery="steer")
                    self.store.append_event(self.thread.id, reserved, send.task_id)
                outcome = await steering.steer_turn(turn_id, send.text)
                self.sent(
                    send, Sent(task_id=send.task_id, delivery="steer", outcome=outcome or "steered")
                )
            case Interrupt():
                await self.session().interrupt()
            case Respond(reply=reply):
                await self.session().respond(reply)
            case Check(text=text):
                self.check(state.task.id, text)
            case Close():
                await self.close()
            case Record(task=task):
                self.record(task, item, task.id == state.task.id)
                if task.id == state.task.id:
                    self.follow(task.id)
            case Push(task=task):
                await self.push(task)
            case AddNote(call=call, text=text, expires_at=expires_at):
                if time.monotonic() >= expires_at:
                    if call is not None:
                        self.answer(call, response(Refusal(kind="note_unrecorded", fields={})))
                    return
                self.store.append_event(self.thread.id, Note(text=text), state.task.id)
                if call is not None:
                    self.answer(call, response(state.task))
            case AnswerCaller(call=call, answer=answer):
                if isinstance(answer, Sent) and isinstance(item, SendCmd):
                    self.sent(item, answer)
                else:
                    self.answer(call, response(answer))
            case Notify(calls=calls, task=task):
                delivered = [self.answer(call, Response(task=task)) for call in calls]
                if not any(delivered):
                    raise Undelivered(task.id)
            case _:
                assert_never(effect)

    def sent(self, send: SendCmd, answer: Sent) -> None:
        event = Send(text=send.text, delivery=answer.outcome, receipt=send.receipt)
        reply = response(answer)
        try:
            self.store.append_event(self.thread.id, event, answer.task_id)
        except Exception as error:
            self.failure(error)
            if send.receipt and send.delivery == "steer":
                reply = response(Refusal(kind="send_unknown", fields={"task_id": send.task_id}))
        self.answer(send.call, reply)

    async def open(self, task_id: TaskId) -> None:
        self.follow(task_id)
        thread = self.thread
        route = self.deps.routes.get(thread.target.route)
        if route is None:
            raise HarnessError("protocol")
        await route.health()
        route_env = route.env(thread.target)
        task_scratch = self.store.scratch(task_id)
        scratch_group = self.group_folder(task_id)
        spec = SessionSpec(
            target=thread.target,
            cwd=thread.cwd,
            env=worker_env(
                self.worker,
                route_env,
                thread,
                task_id,
                self.deps.environ,
                scratch=(
                    task_scratch
                    if scratch_group is not None
                    else (self.store.thread_dir(thread.id) / "scratch").absolute()
                ),
                config_variables=self.deps.config.variables,
            ),
            route=route_env,
            runtime_mode=thread.runtime_mode,
            interaction_mode=thread.interaction_mode,
            resume=thread.native_id,
            scratch_group=scratch_group,
            background_output=render(
                PromptKey.BACKGROUND_OUTPUT,
                audience_harness=thread.target.harness,
                prompts_dir=self.deps.config.prompts_dir,
                output="{output}",
            ),
            background_completed=render(
                PromptKey.BACKGROUND_COMPLETED,
                audience_harness=thread.target.harness,
                prompts_dir=self.deps.config.prompts_dir,
                exit="{exit}",
                command="{command}",
                output="{output}",
            ),
            plan_captured=render(
                PromptKey.PLAN_CAPTURED,
                audience_harness=thread.target.harness,
                prompts_dir=self.deps.config.prompts_dir,
            ),
        )
        stack = AsyncExitStack()
        try:
            session = await stack.enter_async_context(self.worker.open(spec))
        except BaseException as error:
            await stack.aclose()
            failure = open_failure(
                self.worker, self.thread.target.harness, self.deps.config.prompts_dir, error
            )
            if failure is error:
                raise
            raise failure from error
        self.live = Live(
            session=session, stack=stack, pump=self.group.create_task(self.pump(session))
        )
        self.scratch_task_id = task_id
        self.group_scratch = scratch_group is not None
        try:
            if session.native_id != thread.native_id:
                self.thread = replace(thread, native_id=session.native_id)
                self.store.save(self.thread)
        finally:
            self.store.record_procs(thread.id, [proc_ref(pid) for pid in session.pids])
        self.note("opened", pids=",".join(str(pid) for pid in session.pids))

    def group_folder(self, task_id: TaskId) -> Path | None:
        task_scratch = self.store.scratch(task_id)
        if (
            task_scratch.is_relative_to((self.store.root / "groups").resolve())
            and task_scratch.name == task_id
        ):
            return task_scratch.parent
        return None

    async def pump(self, session: Session) -> None:
        """Copy the session's events into the inputs; its end is one HarnessFailed."""
        ended = HarnessFailed(kind="crashed")
        try:
            async for event in session.events():
                if isinstance(event, (TurnEnded, UsageUpdated)) and event.usage is not None:
                    usage = event.usage
                    route = self.deps.config.routes.get(self.thread.target.route)
                    if route is not None:
                        usage = replace(
                            usage,
                            model=route.models.get(self.thread.target.model, usage.model),
                            billing="metered",
                        )
                    event = replace(event, usage=usage)
                await self.inputs.put(event)
        except HarnessError as error:
            ended = HarnessFailed(kind=error.kind)
        except Exception as error:
            self.failure(error)
        await self.inputs.put(ended)

    async def close(self) -> None:
        live, self.live = self.live, None
        if live is None:
            return
        shared = daemons(self.deps)
        roots = (os.getpid(), *live.session.pids) if self.own_process else live.session.pids
        children = descendants(roots, prune=shared)
        self.store.record_procs(self.thread.id, children)
        live.pump.cancel()
        try:
            await live.stack.aclose()
        finally:
            adopted = (
                descendants((os.getpid(), *live.session.pids), prune=shared)
                if self.own_process
                else []
            )
            self.store.record_procs(self.thread.id, adopted)
            await asyncio.to_thread(stop, [*children, *adopted])
            reap([*children, *adopted])

    def record(self, task: Task, item: Input, active: bool) -> None:
        """Save the task; a follow-up's folder is created exclusively, never over another task."""
        if not self.store.exists(task.id):
            assert isinstance(item, SendCmd)
            reserved = None
            if item.receipt:
                reserved = SendReserved(
                    receipt=item.receipt, delivery="started" if active else "queued"
                )
            self.store.follow_up(task, item.text, item.schema, reserved)
        elif self.store.task(task.id).thread_id == task.thread_id:
            self.store.save(task)
        else:
            raise FileExistsError(task.id)
        if isinstance(item, CloseCmd) and active:
            latest = self.store.latest(task.thread_id)
            if latest.thread_phase != "ended":
                self.store.save(replace(latest, thread_phase="ended"))
        self.measure_settled(task)

    def consumed_by_reducer(self, task: Task) -> bool:
        return any(
            candidate.status not in ("failed", "cancelled")
            and owner_key(self.store.thread(candidate.thread_id).owner)
            == owner_key(self.thread.owner)
            for candidate in self.store.reducers(task.id)
        )

    async def push(self, task: Task) -> None:
        if task.status in TERMINAL and self.consumed_by_reducer(task):
            raise Undelivered(task.id)
        owner = self.thread.owner
        harness = self.deps.harnesses.get(owner.harness or "")
        if harness is None:
            raise HarnessError("protocol")
        if harness.orchestrator.batch_completions and task.status in TERMINAL:
            await self.push_batch(task)
            return
        text = render_delivery(
            [task],
            budget_bytes=self.thread.limits.result_budget_bytes,
            audience_harness=owner.harness,
            prompts_dir=self.deps.config.prompts_dir,
            waiting=self.waiting_on,
            notes=self.store.latest_note,
        )
        await harness.orchestrator.push(owner, text)
        self.metrics.record_push(len(text), items=1, task_id=task.id)

    def waiting_on(self, task: Task) -> tuple[Task, ...]:
        return self.store.delegated_running(task.thread_id)

    async def push_batch(self, task: Task) -> None:
        owner = self.thread.owner
        path = self.store.locks_dir / f"{owner_key(owner)}-delivery.lock"
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.05)
            tasks = [
                candidate
                for candidate in self.store.tasks().tasks
                if candidate.status in TERMINAL
                and not self.consumed_by_reducer(candidate)
                and candidate.delivery in ("pending", "pushed")
                and owner_key(self.store.thread(candidate.thread_id).owner) == owner_key(owner)
                and not (self.store.task_dir(candidate.id) / "push-receipt").exists()
            ]
            if not tasks:
                return
            text = render_delivery(
                tasks,
                budget_bytes=min(self.thread.limits.result_budget_bytes, 16000),
                audience_harness=owner.harness,
                prompts_dir=self.deps.config.prompts_dir,
                notes=self.store.latest_note,
            )
            await self.deps.harnesses[owner.harness or ""].orchestrator.push(owner, text)
            self.metrics.record_push(len(text), items=len(tasks))
            for candidate in tasks:
                write_atomic(self.store.task_dir(candidate.id) / "push-receipt", candidate.id)
        finally:
            os.close(fd)
        await asyncio.gather(
            *(self.consume(candidate) for candidate in tasks if candidate.id != task.id)
        )

    def answer(self, call: CallId, reply: Response) -> bool:
        future = self.calls.pop(call, None)
        if future is None or future.done():
            return False
        future.set_result(reply)
        return True

    def reply(self, request: ReplyRequest, peer: int | None) -> Reply | None:
        if request.verdict is None:
            return Answer(request_id=request.request_id, text=request.text, choice=request.choice)
        if peer is None or not may_decide(peer, self.deps.harnesses):
            return None
        return Decision(request_id=request.request_id, verdict=request.verdict)

    async def handle(self, request: Request, peer: int | None) -> Response:
        """Turn one control request into an input and wait for step() to answer it."""
        call = CallId(str(next(self.ids)))
        item: Input
        match request:
            case SendRequest():
                item = SendCmd(
                    call=call,
                    task_id=request.task_id,
                    text=request.text,
                    delivery=request.delivery,
                    now=self.deps.clock(),
                    schema=request.schema,
                    receipt=request.receipt,
                )
            case ReplyRequest():
                reply = self.reply(request, peer)
                if reply is None:
                    fields = {"task_id": self.task_id, "request_id": request.request_id}
                    return Response(refusal=Refusal(kind="cannot_approve", fields=fields))
                item = ReplyCmd(call=call, task_id=request.task_id, reply=reply)
            case CloseRequest():
                item = CloseCmd(call=call)
            case ReownRequest(thread=thread):
                item = ReownCmd(call=call, thread=thread)
            case CancelRequest():
                item = CancelCmd(call=call, task_id=request.task_id)
            case WatchRequest(task_id=task_id):
                item = WatchCmd(call=call, task_id=task_id)
            case WaitRequest(task_id=task_id):
                item = WaitCmd(call=call, task_id=task_id, caller=request.caller)
            case NoteRequest(text=text, expires_at=expires_at):
                item = NoteCmd(call=call, text=text, expires_at=expires_at)
            case _:
                assert_never(request)
        future: asyncio.Future[Response] = asyncio.get_running_loop().create_future()
        self.calls[call] = future
        try:
            await self.inputs.put(item)
            return await future
        finally:
            self.calls.pop(call, None)
            if isinstance(request, (WaitRequest, WatchRequest)):
                self.backlog.append(WaitGone(call=call))
                self.inputs.put_nowait(WaitGone(call=call))

    async def drain_turn(self, previous: ThreadState) -> None:
        turn = previous.turn_id
        while True:
            item = await self.inputs.get()
            if not isinstance(item, Event):
                self.backlog.append(item)
                continue
            if isinstance(item, HarnessFailed):
                raise HarnessError(item.kind)
            if isinstance(item, TurnStarted):
                turn = item.turn_id
                self.turn_tasks[turn] = previous.task.id
            if isinstance(item, TurnEnded):
                self.backlog.append(item)
                if item.turn_id == turn:
                    return
            else:
                self.store.append_event(self.thread.id, item, previous.task.id)

    def reconcile_late_turn(self, item: TurnEnded, current_id: TaskId) -> bool:
        previous_id = self.turn_tasks.pop(item.turn_id, current_id)
        if previous_id == current_id:
            return False
        previous = self.store.task(previous_id)
        reconciled, _ = usage_event(initial_state(previous), item, self.caps())
        if reconciled.task != previous:
            self.store.save(reconciled.task)
        self.measure_settled(reconciled.task)
        return True

    async def drain(self, state: ThreadState) -> ThreadState:
        """Answer the inputs still queued once the thread has ended, as step() decides."""
        while not self.inputs.empty():
            item = self.inputs.get_nowait()
            self.measure(item, state.task.id)
            if isinstance(item, TurnEnded) and self.reconcile_late_turn(item, state.task.id):
                continue
            state, effects = step(state, item, self.caps())
            for effect in effects:
                if isinstance(effect, AddNote):
                    try:
                        await self.carry_out(effect, state, item)
                    except Exception as error:
                        self.failure(error)
                        if effect.call is not None:
                            refusal = Refusal(kind="note_unrecorded", fields={})
                            self.answer(effect.call, response(refusal))
                elif isinstance(effect, AnswerCaller | Notify | Record):
                    with contextlib.suppress(Undelivered):
                        await self.carry_out(effect, state, item)
        return state

    def hang_up(self) -> None:
        """Close every caller still waiting, so none waits on a supervisor that is gone."""
        for future in self.calls.values():
            future.cancel()

    async def dependency(self, task_id: TaskId) -> Task:
        while True:
            task = self.store.task(task_id)
            if task.status in TERMINAL:
                return task
            try:
                reply = await call(
                    socket_path(self.store.root, task.thread_id, self.deps.environ),
                    WatchRequest(task_id=task_id),
                )
                if reply.task is not None and reply.task.status in TERMINAL:
                    return reply.task
            except Unreachable:
                if provably_dead(task.supervisor):
                    return self.store.mark_lost(task.id, lost)
                await asyncio.sleep(0.05)

    async def consume(self, task: Task) -> None:
        async with asyncio.timeout(EFFECT_TIMEOUT_S):
            while self.store.task(task.id).delivery == "pending":
                try:
                    response = await call(
                        socket_path(self.store.root, task.thread_id, self.deps.environ),
                        WaitRequest(task_id=task.id),
                        EFFECT_TIMEOUT_S,
                    )
                except (Unreachable, TimeoutError):
                    pass
                else:
                    if response.task is not None:
                        return
                    if response.refusal is not None and response.refusal.kind == "control_version":
                        return
                with self.store.lock(self.store.thread(task.thread_id).owner):
                    latest = self.store.latest(task.thread_id)
                    if latest.supervisor is None or provably_dead(latest.supervisor):
                        found = self.store.task(task.id)
                        self.store.save(replace(found, delivery="read"))
                        return
                await asyncio.sleep(0.05)

    async def begin(self, task: Task) -> None:
        inputs = await asyncio.gather(*(self.dependency(task_id) for task_id in task.after))
        if inputs:
            folder = self.store.scratch(task.id) / "inputs"
            folder.mkdir(mode=0o700, exist_ok=True)
            manifest = []
            for source in inputs:
                write_atomic(folder / f"{source.id}.md", source.result or "")
                manifest.append(
                    {
                        "task": source.id,
                        "target": self.store.thread(source.thread_id).target.name,
                        "title": source.title,
                        "status": source.status,
                        "failure": source.failure,
                    }
                )
            write_atomic(folder / "manifest.json", json.dumps(manifest))
            await asyncio.gather(*(self.consume(source) for source in inputs))
        text = self.store.prompt(task.id)
        if inputs:
            text += "\n\n" + render(
                PromptKey.REDUCER_INPUTS,
                audience_harness=self.thread.target.harness,
                prompts_dir=self.deps.config.prompts_dir,
                folder=str(folder),
            )
        await self.inputs.put(
            DependenciesReady(
                task_id=task.id,
                text=text,
                unsuccessful_inputs=tuple(
                    source.id for source in inputs if source.status != "completed"
                ),
            )
        )

    async def tick(self) -> None:
        limits = self.thread.limits
        low, high = TICK_RANGE_S
        stall_s = (
            self.thread.target.stall_s if self.thread.target.stall_s is not None else limits.stall_s
        )
        interval = self.deps.tick_s or min(
            max(min(limits.idle_close_s / TICKS_PER_CLOSE, stall_s), low), high
        )
        while True:
            await asyncio.sleep(interval)
            running = self.task_id and self.store.task(self.task_id).status == "running"
            if running or not any(
                self.store.thread(task.thread_id).owner.parent_thread == self.thread.id
                for task in self.store.active_tasks()
            ):
                await self.inputs.put(IdleTick(now=self.deps.clock()))

    async def watch_owner(self) -> None:
        while True:
            owner = self.thread.owner
            await gone(owner.proc)
            if owner != self.thread.owner:
                continue
            if is_running(owner.proc):
                await asyncio.sleep(0.01)
                continue
            self.note("owner_gone", pid=owner.proc.pid)
            await self.inputs.put(OwnerGone())
            return


@contextlib.contextmanager
def exclusive(path: Path) -> Generator[bool, None, None]:
    """Hold path's lock for the block; yields False if another supervisor holds it."""
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


async def supervise(
    thread_id: ThreadId,
    deps: Deps,
    ready: Callable[[], None] = lambda: None,
    *,
    own_process: bool = False,
) -> Task:
    """Run one thread until it ends, then fail what is unfinished and stop its processes."""
    store = deps.store
    if own_process:
        enable_subreaper()
    try:
        return await shell_up(thread_id, deps, ready, own_process=own_process)
    finally:
        if own_process:
            roots = [os.getpid()]
            roots += [proc.pid for proc in store.procs(thread_id) if is_running(proc)]
            store.record_procs(thread_id, descendants(roots, prune=daemons(deps)))
        recorded = store.procs(thread_id)
        stop(recorded)
        reap(recorded)


async def shell_up(
    thread_id: ThreadId, deps: Deps, ready: Callable[[], None], *, own_process: bool = False
) -> Task:
    store = deps.store
    thread = store.thread(thread_id)
    with store.lock(thread.owner):
        tasks = sorted(
            (task for task in store.tasks().tasks if task.thread_id == thread_id),
            key=lambda task: task.created,
        )
        pending = [task for task in tasks if task.status == "starting"]
        supervisor = proc_ref()
        store.record_build(thread_id, supervisor, build_id())
        for task in tasks:
            if task.status in ("running", "waiting"):
                store.save(lost(task))
        recovered = tuple(replace(task, supervisor=supervisor) for task in pending)
        state = initial_state(recovered[0] if recovered else tasks[-1])
        state = replace(
            state,
            task=replace(state.task, supervisor=supervisor),
            queue=tuple(Queued(task=task, text=store.prompt(task.id)) for task in recovered[1:]),
        )
        for task in recovered:
            store.save(task)
        store.save(state.task)
    log_path = store.thread_dir(thread_id) / LOG_FILE
    log_path.touch(mode=0o600)
    with log_path.open("a") as log:
        shell: Shell | None = None
        detail = None
        try:
            async with asyncio.TaskGroup() as group:
                shell = Shell(thread, deps, group, log, own_process=own_process)
                shell.follow(state.task.id)
                path = socket_path(store.root, thread_id, deps.environ)
                async with serve(path, shell.handle):
                    background = (
                        group.create_task(shell.watch_owner()),
                        group.create_task(shell.tick()),
                    )
                    shell.note("ready", pid=os.getpid(), task=state.task.id)
                    ready()
                    if state.task.status == "starting":
                        if state.task.after:
                            shell.dependencies = group.create_task(shell.begin(state.task))
                            background = (*background, shell.dependencies)
                        else:
                            shell.backlog.append(
                                DependenciesReady(
                                    task_id=state.task.id,
                                    text=store.prompt(state.task.id),
                                )
                            )
                    state = await shell.run(state)
                    await shell.close()
                    for task in background:
                        task.cancel()
                state = await shell.drain(state)
        except BaseException as error:
            if shell is not None:
                shell.failure(error)
            while isinstance(error, BaseExceptionGroup):
                error = error.exceptions[0]
            detail = type(error).__name__
            for frame in reversed(traceback.extract_tb(error.__traceback__)):
                path = Path(frame.filename)
                if path.is_relative_to(Path(__file__).parent):
                    detail += f" {path.name}:{frame.lineno}"
                    break
            raise
        finally:
            if shell is not None:
                with contextlib.suppress(Exception):
                    await shell.close()
                shell.hang_up()
            final = store.task(state.task.id)
            if final.thread_id != thread_id:
                final = state.task
            elif final.status not in TERMINAL:
                final = replace(lost(final), failure_detail=detail)
                store.save(final)
            if shell is not None:
                shell.measure_settled(final, closing=True)
                shell.note("exit", status=final.status)
    return final


def run(thread_id: ThreadId, deps: Deps, ready_fd: int | None) -> int:
    """The supervise command: one supervisor per thread, reporting ready on ready_fd."""

    def ready() -> None:
        if ready_fd is not None:
            os.write(ready_fd, READY)
            os.close(ready_fd)

    async def main() -> None:
        current = asyncio.current_task()
        assert current is not None
        loop = asyncio.get_running_loop()

        def cancel_once() -> None:
            for signum in SIGNALS:
                loop.add_signal_handler(signum, lambda: None)
            current.cancel()

        for signum in SIGNALS:
            loop.add_signal_handler(signum, cancel_once)
        await supervise(thread_id, deps, ready, own_process=True)

    with exclusive(deps.store.thread_dir(thread_id) / LOCK_FILE) as held:
        if not held:
            return 1
        with contextlib.suppress(asyncio.CancelledError):
            asyncio.run(main())
    return 0
