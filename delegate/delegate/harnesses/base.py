"""Harness, OrchestratorRole, WorkerRole, capabilities, Session and Steering."""

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeGuard

from delegate.types import (
    Effort,
    Event,
    HarnessError,
    LoginState,
    NativeSessionId,
    PlanWindow,
    Reply,
    RuntimeMode,
    SteeringAvailability,
)

if TYPE_CHECKING:
    import asyncio

    from delegate.config import Target
    from delegate.model import Owner
    from delegate.routes.base import RouteEnv
    from delegate.usage import Price

SESSION_ENVS = {
    "fake": "DG_FAKE_SESSION",
    "claude": "CLAUDE_CODE_SESSION_ID",
    "codex": "CODEX_THREAD_ID",
    "agy": "ANTIGRAVITY_CONVERSATION_ID",
    "prime-agent": "PRIME_AGENT_INTERNAL_DAEMON_WORKER_ACTIVE_SESSION_ID",
}
PR_SET_PDEATHSIG = 1
STREAM_LIMIT = 16 * 1024 * 1024
END_TIMEOUT_S = 2.0


def is_effort(value: object) -> TypeGuard[Effort]:
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


@dataclass(frozen=True, kw_only=True, slots=True)
class OrchestratorCapabilities:
    runs_background_commands: bool
    shell_timeout_s: int | None
    sandboxed_shell: bool
    can_receive_push: bool


@dataclass(frozen=True, kw_only=True, slots=True)
class WorkerCapabilities:
    can_ask_questions: bool
    can_request_approval: bool
    can_resume: bool
    modes: tuple[RuntimeMode, ...]
    can_steer: SteeringAvailability = "no"
    approval_modes: tuple[RuntimeMode, ...] = ("approval-required", "auto-accept-edits", "auto")


@dataclass(frozen=True, kw_only=True, slots=True)
class ProcInfo:
    """A process as an orchestrator role inspects it."""

    pid: int
    started: float
    argv: tuple[str, ...]
    exe: str


class EffortDiscoveryError(RuntimeError):
    """A harness probe failed, so accepted effort values could not be checked."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


@dataclass(frozen=True, kw_only=True, slots=True)
class ModelInfo:
    id: str
    price: Price | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class SessionSpec:
    target: Target
    cwd: Path
    env: Mapping[str, str] = field(repr=False)
    route: RouteEnv
    runtime_mode: RuntimeMode
    private_socket: Path | None = None
    resume: NativeSessionId | None = None
    background_completed: str = ""
    background_output: str = ""
    scratch_group: Path | None = None


class Steering:
    async def steer_turn(self, turn_id: str, text: str) -> Literal["prompt"] | None:
        raise HarnessError("steer_rejected")


class Session(ABC):
    """One live worker; each method returns once the harness accepts the call."""

    native_id: NativeSessionId | None
    steering: Steering | None
    pids: tuple[int, ...]
    plan_state: tuple[PlanWindow, ...] = ()

    @abstractmethod
    async def prompt(self, text: str, output_schema: Mapping[str, object] | None) -> None:
        """Start a turn; output_schema is the task's, for a harness that enforces it natively."""

    @abstractmethod
    async def interrupt(self) -> None: ...

    @abstractmethod
    async def respond(self, reply: Reply) -> None: ...

    @abstractmethod
    def events(self) -> AsyncIterator[Event]: ...


class WorkerRole(ABC):
    scratch_roots_at_open: bool = False
    private_daemon: Callable[[Sequence[str], Path], bool] | None = None
    option_names: frozenset[str] = frozenset()
    credential_env: tuple[str, ...] = ()
    credential_names: tuple[str, ...] = ()

    def accepts_option(self, name: str) -> bool:
        return name in self.option_names

    def enforces_schema(self, schema: Mapping[str, object]) -> bool:
        """Whether this worker enforces output_schema natively for schema."""
        return False

    def passed_env_names(self, target: Target) -> tuple[str, ...]:
        """Variables this worker copies from dg's environment because target options name them."""
        return ()

    @abstractmethod
    def capabilities(self, version: str) -> WorkerCapabilities: ...

    @abstractmethod
    def open(self, spec: SessionSpec) -> AbstractAsyncContextManager[Session]: ...

    @abstractmethod
    def list_models(self, route: RouteEnv) -> list[ModelInfo]: ...

    def effort_values(self, target: Target, route: RouteEnv) -> tuple[Effort, ...] | None:
        """Accepted effort values for target on route, or None when not advertised."""
        return None

    def login_status(
        self,
        route: RouteEnv,
        environ: Mapping[str, str],
        route_key: str | None = None,
    ) -> LoginState:
        """Whether the worker would authenticate locally, where the harness can tell."""
        return "unknown"

    def sandbox_probe(
        self, platform: str, environ: Mapping[str, str], timeout_s: float
    ) -> str | None:
        """Run a sandbox smoke check on platform, returning the first error line or None."""
        return None


@dataclass(frozen=True, kw_only=True, slots=True)
class SetupHook:
    settings: str
    event: str
    matcher: str
    argv: tuple[str, ...]


class OrchestratorRole(ABC):
    skill_directories: tuple[str, ...] = ()
    setup_hooks: tuple[SetupHook, ...] = ()
    session_env: str | None = None
    batch_completions: bool = False

    def push_ready(self, owner: Owner) -> bool:
        return True

    @abstractmethod
    def capabilities(self, version: str) -> OrchestratorCapabilities: ...

    @abstractmethod
    def is_me(self, proc: ProcInfo) -> bool: ...

    def daemon(self, argv: Sequence[str]) -> bool:
        """Whether argv starts this harness's shared service, which outlives its client."""
        return False

    @abstractmethod
    def modes(self, proc: ProcInfo, session: str | None) -> RuntimeMode | None: ...

    @abstractmethod
    async def push(self, owner: Owner, text: str) -> None: ...

    def on_hook(self, event: str, payload: Mapping[str, object]) -> None:
        return None


class Harness(ABC):
    supports_proxy = False
    name: str
    worker: WorkerRole
    orchestrator: OrchestratorRole

    def binary(self, environ: Mapping[str, str]) -> str:
        """The executable to resolve on PATH, or an empty string when there is none."""
        return ""

    @abstractmethod
    def version(self) -> str: ...


Harnesses = Mapping[str, Harness]


def die_with_parent() -> None:
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)


async def spawn(
    argv: Sequence[str], *, env: Mapping[str, str], cwd: Path
) -> asyncio.subprocess.Process:
    """Start a worker in its own process group, piped on stdio; on Linux it dies with its parent."""
    import asyncio

    return await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=dict(env),
        cwd=cwd,
        start_new_session=True,
        preexec_fn=die_with_parent if sys.platform == "linux" else None,
        limit=STREAM_LIMIT,
    )


async def end(process: asyncio.subprocess.Process, timeout_s: float = END_TIMEOUT_S) -> None:
    """Close a worker's stdin, give it timeout_s to exit, then kill what is left of its group."""
    import asyncio

    if process.stdin is not None:
        process.stdin.close()
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(process.wait(), timeout_s)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    await process.wait()


def writable_roots(spec: SessionSpec) -> tuple[str, ...]:
    scratch = spec.env.get("DG_SCRATCH")
    if scratch is None:
        return ()
    folder = Path(scratch).resolve()
    return (str(folder),) + (
        (str(spec.scratch_group.resolve()),) if spec.scratch_group is not None else ()
    )


async def write_stdin(process: asyncio.subprocess.Process | None, data: str) -> None:
    stdin = None if process is None else process.stdin
    if stdin is None or stdin.is_closing():
        raise HarnessError("crashed")
    stdin.write(data.encode())
    try:
        await stdin.drain()
    except (BrokenPipeError, ConnectionResetError) as error:
        raise HarnessError("crashed") from error


def unwrap_single(error: BaseExceptionGroup) -> BaseException:
    """The one exception a task group wrapped, so callers see it instead of a group."""
    return error.exceptions[0] if len(error.exceptions) == 1 else error


@cache
def version_output(command: tuple[str, ...], timeout_s: float) -> str:
    try:
        found = subprocess.run(
            [*command, "--version"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return found.stdout
