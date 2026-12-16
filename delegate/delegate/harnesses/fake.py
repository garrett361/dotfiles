"""A scripted harness that runs as a real subprocess, for tests."""

import argparse
import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from typing_extensions import override

from delegate.config import Target
from delegate.harnesses.base import (
    Harness,
    ModelInfo,
    OrchestratorCapabilities,
    OrchestratorRole,
    ProcInfo,
    Session,
    SessionSpec,
    Steering,
    WorkerCapabilities,
    WorkerRole,
    end,
    spawn,
)
from delegate.model import Owner
from delegate.routes.base import RouteEnv
from delegate.types import (
    RUNTIME_MODES,
    Answer,
    Approval,
    Billing,
    Effort,
    Event,
    HarnessError,
    HarnessFailed,
    InteractionMode,
    Message,
    NativeSessionId,
    Question,
    Reply,
    RequestId,
    RuntimeMode,
    TurnEnded,
    TurnStarted,
    Usage,
    UsageUpdated,
)
from delegate.usage import Price

if TYPE_CHECKING:
    from pydantic import TypeAdapter

NAME = "fake"
MODULE = "delegate.harnesses.fake"
WORKER = "worker"
ORCHESTRATOR = "orchestrator"
SESSION_ENV = "DG_FAKE_SESSION"
INBOX_ENV = "DG_FAKE_INBOX"
NO_PUSH_ENV = "DG_FAKE_NO_PUSH"
META_SESSION = "dg.fake/session"
KEY_ENV = "DG_FAKE_API_KEY"
DROPPED_KEY_ENV = "DG_FAKE_UNPASSED_KEY"
BINARY_ENV = "DG_FAKE_BINARY"
SESSIONS_OPTION = "sessions"
STEER_OPTION = "steer"
EFFORTS_OPTION = "efforts"
NO = "no"
NONE = "none"
MODELS = ("scripted", "scripted-large")
EFFORTS: tuple[Effort, ...] = ("low", "medium", "high")
PRICE = Price(input=1.0, output=1.0)
SKILLS = frozenset({"review"})
DIRECTIVE = "@"
SEPARATOR = "|"
STEERED = "steered"
QUIET = "quiet"
STEER_TIMEOUT_S = 10.0
SLEEPER = (sys.executable, "-c", "import time; time.sleep(600)")
OPEN_TIMEOUT_S = 10.0
STREAM_LIMIT = 16 * 1024 * 1024
DEFAULT_USAGE = "100 20"
RECORD_TYPES: Mapping[str, type] = {
    cls.__name__: cls for cls in (*get_args(Event), *get_args(Reply))
}


@cache
def adapter(kind: str) -> "TypeAdapter[Any]":
    from pydantic import TypeAdapter

    return TypeAdapter(RECORD_TYPES[kind])


def encode(record: Event | Reply) -> str:
    return json.dumps({"type": type(record).__name__, **asdict(record)})


def decode_event(line: str | bytes) -> Event:
    record = json.loads(line)
    return adapter(record.pop("type")).validate_python(record)


def decode_reply(record: Mapping[str, object]) -> Reply:
    fields = dict(record)
    return adapter(str(fields.pop("type"))).validate_python(fields)


class FakeSteering(Steering):
    def __init__(self, session: "FakeSession") -> None:
        self.session = session

    @override
    async def steer_turn(self, turn_id: str, text: str) -> None:
        if self.session.turn_id != turn_id:
            raise HarnessError("steer_rejected")
        taken = asyncio.get_running_loop().create_future()
        self.session.steers.append(taken)
        await self.session.send({"op": "steer", "turn_id": turn_id, "text": text})
        try:
            accepted = await asyncio.wait_for(taken, STEER_TIMEOUT_S)
        except TimeoutError as error:
            raise HarnessError("steer_rejected") from error
        if not accepted:
            raise HarnessError("steer_rejected")


class FakeSession(Session):
    def __init__(
        self, process: asyncio.subprocess.Process, native_id: str, steerable: bool
    ) -> None:
        self.process = process
        self.native_id = NativeSessionId(native_id)
        self.pids = (process.pid,)
        self.steering = FakeSteering(self) if steerable else None
        self.steers: list[asyncio.Future[bool]] = []
        self.turn_id: str | None = None

    async def send(self, op: Mapping[str, object]) -> None:
        stdin = self.process.stdin
        if stdin is None or stdin.is_closing():
            raise HarnessError("crashed")
        stdin.write((json.dumps(op) + "\n").encode())
        try:
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as error:
            raise HarnessError("crashed") from error

    @override
    async def prompt(self, text: str, output_schema: Mapping[str, object] | None) -> None:
        await self.send({"op": "prompt", "text": text})

    @override
    async def interrupt(self) -> None:
        await self.send({"op": "interrupt"})

    @override
    async def respond(self, reply: Reply) -> None:
        await self.send({"op": "respond", "reply": json.loads(encode(reply))})

    @override
    async def events(self) -> AsyncIterator[Event]:
        stdout = self.process.stdout
        assert stdout is not None
        while line := await stdout.readline():
            record = json.loads(line)
            if STEERED in record:
                if self.steers and not self.steers[0].done():
                    self.steers[0].set_result(record[STEERED])
                self.steers = self.steers[1:]
                continue
            event = decode_event(line)
            if isinstance(event, TurnStarted):
                self.turn_id = event.turn_id
            elif isinstance(event, TurnEnded):
                self.turn_id = None
            yield event


def sessions_dir(options: Mapping[str, str]) -> Path:
    return Path(options.get(SESSIONS_OPTION) or Path(tempfile.gettempdir()) / "dg-fake")


@contextlib.asynccontextmanager
async def open_session(spec: SessionSpec) -> AsyncGenerator[Session]:
    argv = [sys.executable, "-m", MODULE, WORKER, "--sessions"]
    argv += [str(sessions_dir(spec.target.options)), "--model", spec.target.model]
    argv += ["--resume", spec.resume] if spec.resume else []
    argv += ["--effort", json.dumps(spec.target.effort)] if spec.target.effort is not None else []
    process = await spawn(argv, env=spec.env, cwd=spec.cwd)
    try:
        assert process.stdout is not None
        line = await asyncio.wait_for(process.stdout.readline(), OPEN_TIMEOUT_S)
        if not line:
            raise HarnessError("crashed")
        steerable = spec.target.options.get(STEER_OPTION) != NO
        yield FakeSession(process, json.loads(line)["native_id"], steerable)
    finally:
        await end(process)


class FakeWorker(WorkerRole):
    option_names = frozenset({SESSIONS_OPTION, STEER_OPTION, EFFORTS_OPTION})

    credential_env = (KEY_ENV,)
    credential_names = (KEY_ENV, DROPPED_KEY_ENV)

    @override
    def capabilities(self, version: str) -> WorkerCapabilities:
        return WorkerCapabilities(
            can_ask_questions=True,
            can_request_approval=True,
            can_resume=True,
            modes=RUNTIME_MODES,
            can_plan=True,
            can_steer="yes",
        )

    @override
    def open(self, spec: SessionSpec) -> contextlib.AbstractAsyncContextManager[Session]:
        return open_session(spec)

    @override
    def list_models(self, route: RouteEnv) -> list[ModelInfo]:
        return [ModelInfo(id=model, price=PRICE) for model in MODELS]

    @override
    def effort_values(self, target: Target, route: RouteEnv) -> tuple[Effort, ...] | None:
        raw = target.options.get(EFFORTS_OPTION)
        if raw is None:
            return EFFORTS
        if raw == NONE:
            return None
        if not raw.strip():
            return ()
        return tuple(
            int(item) if item.lstrip("-").isdigit() else item
            for part in raw.split(",")
            if (item := part.strip())
        )

    @override
    def visible_skills(self) -> frozenset[str]:
        return SKILLS


def flag_value(argv: tuple[str, ...], flag: str) -> str | None:
    if flag in argv[:-1]:
        return argv[argv.index(flag) + 1]
    return None


def append(path: Path, line: str) -> None:
    with path.open("a") as file:
        file.write(line)


class FakeOrchestrator(OrchestratorRole):
    session_env = SESSION_ENV

    @override
    def capabilities(self, version: str) -> OrchestratorCapabilities:
        return OrchestratorCapabilities(
            runs_background_commands=True,
            shell_timeout_s=None,
            sandboxed_shell=False,
            can_receive_push=not os.environ.get(NO_PUSH_ENV),
        )

    @override
    def is_me(self, proc: ProcInfo) -> bool:
        return MODULE in proc.argv and ORCHESTRATOR in proc.argv

    @override
    def modes(
        self, proc: ProcInfo, session: str | None
    ) -> tuple[RuntimeMode | None, InteractionMode | None]:
        mode = flag_value(proc.argv, "--mode")
        runtime = next((known for known in RUNTIME_MODES if known == mode), None)
        return runtime, "plan" if "--plan" in proc.argv else "default"

    @override
    def meta_session(self, meta: Mapping[str, object]) -> str | None:
        session = meta.get(META_SESSION)
        return session if isinstance(session, str) else None

    @override
    async def push(self, owner: Owner, text: str) -> None:
        inbox = os.environ.get(INBOX_ENV)
        if not inbox:
            raise HarnessError("protocol")
        line = json.dumps({"session": owner.session, "text": text}) + "\n"
        await asyncio.to_thread(append, Path(inbox), line)


class FakeHarness(Harness):
    name = NAME
    worker = FakeWorker()
    orchestrator = FakeOrchestrator()

    @override
    def binary(self, environ: Mapping[str, str]) -> str:
        return environ.get(BINARY_ENV) or sys.executable

    @override
    def version(self) -> str:
        return "1"


def emit(record: Event | Mapping[str, object]) -> None:
    text = json.dumps(record) if isinstance(record, Mapping) else encode(record)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def usage(model: str, arg: str) -> Usage:
    """A turn's usage from @usage INPUT OUTPUT [COST] [BILLING]."""
    numbers = arg.split()
    billing = next((known for known in get_args(Billing) if numbers[3:4] == [known]), "api")
    return Usage(
        harness=NAME,
        model=model,
        billing=billing,
        status="complete",
        input_tokens=int(numbers[0]),
        cache_read_tokens=0,
        cache_write_tokens=0,
        output_tokens=int(numbers[1]),
        reasoning_tokens=None,
        reported_cost_usd=float(numbers[2]) if len(numbers) > 2 else None,
    )


def script(text: str) -> list[tuple[str, str]]:
    lines = (line.strip() for line in text.splitlines())
    found = [line[1:].partition(" ") for line in lines if line.startswith(DIRECTIVE)]
    return [(verb, arg.strip()) for verb, _, arg in found]


def hang() -> None:
    while True:
        time.sleep(60)


def reply_value(reply: Reply) -> str | None:
    if isinstance(reply, Answer):
        return reply.choice or reply.text
    return reply.verdict


class FakeWorkerProcess:
    """The worker side: runs each prompt's @directives as one turn."""

    def __init__(self, native: str, record: Path, model: str, effort: Effort | None = None) -> None:
        self.native = native
        self.record = record
        self.model = model
        self.effort = effort
        saved = json.loads(record.read_text()) if record.exists() else {}
        self.turns: int = saved.get("turns", 0)
        self.steers: list[str] = []
        self.replies: dict[str, asyncio.Future[Reply]] = {}
        self.requests = 0
        self.current: asyncio.Task[None] | None = None
        self.rejecting = False
        self.gate = asyncio.Event()

    def save(self) -> None:
        self.record.write_text(json.dumps({"turns": self.turns}))

    async def ask(self, event: Question | Approval) -> str:
        future: asyncio.Future[Reply] = asyncio.get_running_loop().create_future()
        self.replies[event.request_id] = future
        emit(event)
        return f"{reply_value(await future)}"

    def request_id(self) -> RequestId:
        self.requests += 1
        return RequestId(f"r{self.requests}")

    async def act(self, turn_id: str, verb: str, arg: str, final: str) -> str:
        """Run one directive; return the turn's final message so far."""
        if verb == "say":
            emit(Message(turn_id=turn_id, text=arg))
            return arg
        if verb == "ask":
            text, *choices = (part.strip() for part in arg.split(SEPARATOR))
            question = Question(
                request_id=self.request_id(), turn_id=turn_id, text=text, choices=tuple(choices)
            )
            return f"answer={await self.ask(question)}"
        elif verb == "approve":
            approval = Approval(
                request_id=self.request_id(), turn_id=turn_id, action=arg, detail=arg
            )
            return f"verdict={await self.ask(approval)}"
        elif verb == "sleep":
            await asyncio.sleep(float(arg))
        elif verb == "crash":
            os._exit(int(arg or 1))
        elif verb == "hang":
            hang()
        elif verb == "limit":
            emit(HarnessFailed(kind="usage_limit", reset_at=float(arg)))
        elif verb == "json":
            return arg
        elif verb == "gate":
            await self.gate.wait()
        elif verb == "burst":
            for index in range(int(arg)):
                emit(Message(turn_id=turn_id, text=str(index)))
        elif verb == "child":
            child = await asyncio.to_thread(
                subprocess.Popen,
                SLEEPER,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return f"child={child.pid}"
        elif verb == "shell":
            process = await asyncio.create_subprocess_shell(
                arg,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            output, _ = await process.communicate()
            return output.decode().strip()
        elif verb == "nosteer":
            self.rejecting = True
        elif verb == "env":
            return f"{arg}={'set' if os.environ.get(arg) else 'unset'}"
        elif verb == "effort":
            return json.dumps(self.effort)
        return final

    async def turn(self, text: str) -> None:
        turn_id = f"{self.native}-{self.turns}"
        self.turns += 1
        self.steers = []
        self.rejecting = False
        self.save()
        emit(TurnStarted(turn_id=turn_id))
        steps = script(text)
        final = f"turns={self.turns}"
        quiet = any(verb == QUIET for verb, _ in steps)
        turn_usage = usage(self.model, DEFAULT_USAGE)
        try:
            for verb, arg in steps:
                final = await self.act(turn_id, verb, arg, final)
                if verb == "usage":
                    turn_usage = usage(self.model, arg)
                    emit(UsageUpdated(turn_id=turn_id, usage=turn_usage))
        except asyncio.CancelledError:
            emit(TurnEnded(turn_id=turn_id, outcome="interrupted", usage=None))
            raise
        if self.steers:
            final = f"{final} steered={SEPARATOR.join(self.steers)}"
        if not quiet:
            emit(Message(turn_id=turn_id, text=final))
        failed = any(verb in ("fail", "limit") for verb, _ in steps)
        emit(
            TurnEnded(
                turn_id=turn_id,
                outcome="failed" if failed else "completed",
                usage=turn_usage,
            )
        )

    async def run(self, prompts: "asyncio.Queue[str]") -> None:
        while True:
            text = await prompts.get()
            async with asyncio.TaskGroup() as group:
                self.current = group.create_task(self.turn(text))
            self.current = None

    def interrupt(self) -> None:
        if self.current is not None:
            self.current.cancel()

    def respond(self, reply: Reply) -> None:
        future = self.replies.pop(reply.request_id, None)
        if future is not None and not future.done():
            future.set_result(reply)


async def stdin_reader() -> asyncio.StreamReader:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=STREAM_LIMIT)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    return reader


def start_worker(args: argparse.Namespace) -> int:
    sessions = Path(args.sessions)
    sessions.mkdir(parents=True, exist_ok=True)
    native = args.resume or uuid.uuid4().hex[:12]
    record = sessions / f"{native}.json"
    if args.resume and not record.exists():
        return 3
    effort: Effort | None = json.loads(args.effort) if args.effort is not None else None
    return asyncio.run(serve_worker(FakeWorkerProcess(native, record, args.model, effort)))


async def serve_worker(worker: FakeWorkerProcess) -> int:
    """Serve one session; SIGUSR1 opens every @gate, and is armed before the native id is sent."""
    asyncio.get_running_loop().add_signal_handler(signal.SIGUSR1, worker.gate.set)
    worker.save()
    emit({"native_id": worker.native})
    reader = await stdin_reader()
    prompts: asyncio.Queue[str] = asyncio.Queue()
    async with asyncio.TaskGroup() as group:
        runner = group.create_task(worker.run(prompts))
        while line := await reader.readline():
            op = json.loads(line)
            if op["op"] == "prompt":
                prompts.put_nowait(op["text"])
            elif op["op"] == "steer":
                taken = (
                    worker.current is not None
                    and not worker.current.done()
                    and not worker.rejecting
                    and op["turn_id"] == f"{worker.native}-{worker.turns - 1}"
                )
                if taken:
                    worker.steers.append(op["text"])
                emit({STEERED: taken})
            elif op["op"] == "interrupt":
                worker.interrupt()
            elif op["op"] == "respond":
                worker.respond(decode_reply(op["reply"]))
        runner.cancel()
    return 0


def report_background(process: "subprocess.Popen[str]", text: str | None, inbox: Path) -> None:
    stdout, _ = process.communicate(text)
    line = {"background": process.pid, "code": process.returncode, "stdout": stdout}
    append(inbox, json.dumps(line) + "\n")


def serve_orchestrator(args: argparse.Namespace) -> int:
    """Run each JSON line on stdin as its shell tool would, or one MCP server on this stdio."""
    os.environ[SESSION_ENV] = uuid.uuid4().hex[:12]
    os.environ[INBOX_ENV] = args.inbox
    if args.mcp:
        return subprocess.run(args.mcp, check=False).returncode
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("background"):
            process = subprocess.Popen(
                request["argv"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            reporter = threading.Thread(
                target=report_background,
                args=(process, request.get("input"), Path(args.inbox)),
                daemon=True,
            )
            reporter.start()
            emit({"pid": process.pid})
            continue
        text = request.get("input")
        done = subprocess.run(
            request["argv"],
            input=text,
            stdin=subprocess.DEVNULL if text is None else None,
            capture_output=True,
            text=True,
            check=False,
        )
        emit({"code": done.returncode, "stdout": done.stdout, "stderr": done.stderr})
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog=MODULE)
    roles = parser.add_subparsers(dest="role", required=True)
    worker = roles.add_parser(WORKER)
    worker.add_argument("--sessions", required=True)
    worker.add_argument("--model", required=True)
    worker.add_argument("--resume")
    worker.add_argument("--effort")
    orchestrator = roles.add_parser(ORCHESTRATOR)
    orchestrator.add_argument("--inbox", required=True)
    orchestrator.add_argument("--mode")
    orchestrator.add_argument("--plan", action="store_true")
    orchestrator.add_argument("--mcp", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.role == WORKER:
        return start_worker(args)
    return serve_orchestrator(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
