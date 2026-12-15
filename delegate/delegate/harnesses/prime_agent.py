"""prime-agent: its command, capabilities and orchestrator role."""

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from pathlib import Path

from typing_extensions import override

from delegate.config import Target
from delegate.harnesses.acp import (
    QUERY_TIMEOUT_S,
    AcpSession,
    AcpWorker,
    Json,
    MethodSteering,
    as_dict,
    as_list,
    installed_version,
    option_value,
    passed_env,
    probe_acp,
    probe_cached,
    run_command,
    set_effort,
    text_of,
)
from delegate.harnesses.base import (
    EffortDiscoveryError,
    Harness,
    OrchestratorCapabilities,
    OrchestratorRole,
    ProcInfo,
    Session,
    SessionSpec,
    Steering,
    WorkerCapabilities,
)
from delegate.model import Owner
from delegate.routes.base import RouteEnv
from delegate.types import (
    Effort,
    HarnessError,
    HarnessFailed,
    InteractionMode,
    LoginState,
    RuntimeMode,
)

NAME = "prime-agent"
BINARY = "prime-agent"
SESSION_ENV = "PRIME_AGENT_INTERNAL_DAEMON_WORKER_ACTIVE_SESSION_ID"
SOCKET_ENV = "PRIME_AGENT_DAEMON_SOCKET"
SESSION_DIR_ENV = "PRIME_AGENT_SESSION_DIR"
SOCKET_OPTION = "daemon_socket"
SESSION_DIR_OPTION = "session_dir"
PROVIDER_OPTION = "provider"
PRIME_KEY_ENV = "PRIME_API_KEY"
MODEL_CONFIG = "model"
STEERING = "_session/steering"
INJECTED = "injected"
STEERING_META = "steering"
DAEMON_MODE = "daemon"
ACTIVE_STATES = frozenset({"active", "hidden"})
SHELL_HEARTBEAT = re.compile(
    r"(?m)^bash: still running after [0-9.]+s \(pid [0-9]+, snapshot at [^)]*\)\.[^\n]*$"
)
SHELL_SNAPSHOT = re.compile(r"(?m)^<BashSnapshot running pid=[0-9]+ after [^\n]*>$")
BACKGROUND_COMMAND = re.compile(r"The command continues running in the background:")
AUTHENTICATION = re.compile(r"\"category\": \"authentication\"")


def option_env(options: Mapping[str, str]) -> dict[str, str]:
    """The daemon socket and session folder a target names, as prime-agent reads them."""
    found = {
        SOCKET_ENV: options.get(SOCKET_OPTION),
        SESSION_DIR_ENV: options.get(SESSION_DIR_OPTION),
    }
    return {name: value for name, value in found.items() if value}


def model_pair(value: str) -> tuple[str, str] | None:
    """A model option value, a JSON [provider, model] pair."""
    with contextlib.suppress(json.JSONDecodeError):
        pair = json.loads(value)
        if isinstance(pair, list) and len(pair) == 2 and all(isinstance(p, str) for p in pair):
            return pair[0], pair[1]
    return None


def model_value(option: Json, model: str, provider: str | None) -> str | None:
    """The model option's value naming model, and provider if given."""
    for choice in map(as_dict, as_list(option.get("options"))):
        value = text_of(choice.get("value"))
        pair = model_pair(value)
        if pair is not None and pair[1] == model and provider in (None, pair[0]):
            return value
    return None


class PrimeAgentWorker(AcpWorker):
    """prime-agent --mode acp, through its daemon: no modes and no permission requests."""

    option_names = frozenset({SOCKET_OPTION, SESSION_DIR_OPTION, PROVIDER_OPTION})
    credential_names = (PRIME_KEY_ENV,)

    harness = NAME
    hold_limit_s = 30 * 60.0

    def __init__(self, binary: str = BINARY) -> None:
        super().__init__(binary)
        self._probed: dict[str, tuple[Effort, ...] | EffortDiscoveryError | None] = {}

    @override
    def effort_values(self, target: Target, route: RouteEnv) -> tuple[Effort, ...] | None:
        provider = target.options.get(PROVIDER_OPTION)
        key = f"{provider or ''}:{target.model}"
        if key in self._probed:
            cached = self._probed[key]
            if isinstance(cached, EffortDiscoveryError):
                raise cached
            return cached
        version = installed_version(self.binary) if self.binary == BINARY else ""

        def run() -> dict[str, tuple[Effort, ...]] | None:
            folder = Path(tempfile.mkdtemp(dir="/tmp", prefix="dgpa-"))
            socket = folder / "d.sock"
            sessions = folder / "sessions"
            sessions.mkdir()
            env = {
                **os.environ,
                **passed_env(target.options),
                SOCKET_ENV: str(socket),
                SESSION_DIR_ENV: str(sessions),
            }
            argv = [self.binary, "--mode", "acp", "--model", target.model]
            if provider:
                argv += ["--provider", provider]
            argv += ["--daemon-socket", str(socket)]
            try:
                found = asyncio.run(
                    probe_acp(
                        argv,
                        env=env,
                        cwd=folder,
                        model_select=lambda opt: model_value(opt, target.model, provider),
                    )
                )
            finally:
                with contextlib.suppress(OSError, subprocess.SubprocessError):
                    subprocess.run(
                        [self.binary, "shutdown", "--force"],
                        env=env,
                        capture_output=True,
                        timeout=QUERY_TIMEOUT_S,
                        check=False,
                    )
                shutil.rmtree(folder, ignore_errors=True)
            if not found or "" not in found:
                return None
            return {key: found[""]}

        try:
            found = probe_cached(NAME, version, run, key=key)
        except EffortDiscoveryError as error:
            self._probed[key] = error
            raise
        values = found.get(key) if found else None
        self._probed[key] = values
        return values

    @override
    def open(self, spec: SessionSpec) -> AbstractAsyncContextManager[Session]:
        root = spec.target.options.get(SESSION_DIR_OPTION)
        if root is None:
            state = Path(spec.env.get("DG_STATE_DIR", str(spec.cwd)))
            root = str(state / NAME / "sessions")
        folder = Path(root).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        owned = tempfile.mkdtemp(prefix="dg-", dir=folder)
        target = replace(spec.target, options={**spec.target.options, SESSION_DIR_OPTION: owned})
        return super().open(replace(spec, target=target))

    @override
    def argv(self, spec: SessionSpec) -> list[str]:
        options = spec.target.options
        argv = [self.binary, "--mode", "acp", "--model", spec.target.model]
        if options.get(PROVIDER_OPTION):
            argv += ["--provider", options[PROVIDER_OPTION]]
        if options.get(SOCKET_OPTION):
            argv += ["--daemon-socket", options[SOCKET_OPTION]]
        return argv

    @override
    def heartbeat(self, update: Json) -> bool:
        if (
            update.get("sessionUpdate") != "tool_call_update"
            or update.get("status") != "in_progress"
        ):
            return False
        contents = as_list(update.get("content"))
        return bool(contents) and all(
            self.heartbeat_text(text_of(as_dict(as_dict(item).get("content")).get("text")))
            for item in contents
        )

    def heartbeat_text(self, text: str) -> bool:
        return (
            bool(SHELL_HEARTBEAT.search(text))
            and not SHELL_SNAPSHOT.sub("", SHELL_HEARTBEAT.sub("", text)).strip()
        )

    @override
    def background_work(self, update: Json) -> bool | None:
        if update.get("sessionUpdate") != "session_info_update":
            return None
        metadata = as_dict(as_dict(update.get("_meta")).get("ai.primeintellect.prime-agent"))
        jobs = as_dict(metadata.get("quiescence")).get("outstandingBackgroundJobs")
        return jobs > 0 if isinstance(jobs, int) else None

    @override
    def backgrounded(self, update: Json) -> bool:
        if update.get("sessionUpdate") != "tool_call_update":
            return False
        return any(
            BACKGROUND_COMMAND.search(text_of(as_dict(as_dict(item).get("content")).get("text")))
            for item in as_list(update.get("content"))
        )

    @override
    def env(self, spec: SessionSpec) -> dict[str, str]:
        return {**super().env(spec), **option_env(spec.target.options)}

    @override
    def login_status(
        self, route: RouteEnv, environ: Mapping[str, str], route_key: str | None = None
    ) -> LoginState:
        if route_key is None:
            return "unknown"
        return "logged_in" if environ.get(route_key) else "logged_out"

    @override
    def capabilities(self, version: str) -> WorkerCapabilities:
        return WorkerCapabilities(
            can_ask_questions=False,
            can_request_approval=False,
            can_resume=False,
            modes=("full-access",),
            can_plan=False,
        )

    @override
    def visible_skills(self) -> frozenset[str]:
        try:
            listed = subprocess.run(
                [self.binary, "skills", "--json"],
                capture_output=True,
                text=True,
                timeout=QUERY_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return frozenset()
        with contextlib.suppress(json.JSONDecodeError):
            skills = as_list(as_dict(json.loads(listed.stdout)).get("skills"))
            return frozenset(
                text_of(skill.get("name"))
                for skill in map(as_dict, skills)
                if skill.get("state") in ACTIVE_STATES
            )
        return frozenset()

    @override
    async def configure(self, session: AcpSession) -> None:
        """Find the daemon's ids for the new session first, so a failure still stops it."""
        spec = session.spec
        listed = await self.listed(spec, session.native_id or "")
        if listed is not None:
            session.agent_id = text_of(listed.get("id"))
            worker = listed.get("workerPid")
            if isinstance(worker, int):
                session.pids = (*session.pids, worker)
        options = [as_dict(o) for o in as_list(session.started.get("configOptions"))]
        option = next((o for o in options if o.get("id") == MODEL_CONFIG), None)
        current = model_pair(text_of(option.get("currentValue"))) if option else None
        if option is not None and (current is None or current[1] != spec.target.model):
            value = model_value(option, spec.target.model, spec.target.options.get(PROVIDER_OPTION))
            if value is None:
                raise HarnessError("protocol", spec.target.model)
            params = {"sessionId": session.native_id, "configId": MODEL_CONFIG, "value": value}
            reply = await session.request("session/set_config_option", params)
            options = [as_dict(o) for o in as_list(as_dict(reply).get("configOptions"))]
        await set_effort(session, options)

    async def listed(self, spec: SessionSpec, native_id: str) -> Json | None:
        """This session's entry in prime-agent list --json, matched by its long session id."""
        code, stdout = await run_command([self.binary, "list", "--json"], self.env(spec))
        if code != 0:
            return None
        with contextlib.suppress(json.JSONDecodeError):
            for entry in map(as_dict, as_list(as_dict(json.loads(stdout)).get("sessions"))):
                if entry.get("sessionId") == native_id:
                    return entry
        return None

    @override
    def failure(self, code: int, text: str, now: float) -> HarnessFailed | None:
        """prime-agent names a refused key or model in its error data's category."""
        if AUTHENTICATION.search(text):
            return HarnessFailed(kind="auth")
        return super().failure(code, text, now)

    @override
    def steering(self, session: AcpSession) -> Steering | None:
        meta = as_dict(session.info.get("_meta"))
        if as_dict(meta.get(STEERING_META)).get("supported") is not True:
            return None
        return MethodSteering(session, STEERING, INJECTED)

    @override
    async def release(self, session: AcpSession) -> None:
        """Stop the daemon session dg created: sessions outlive their client until stopped."""
        spec = session.spec
        code, stdout = await run_command([self.binary, "list", "--json"], self.env(spec))
        if code != 0:
            raise HarnessError("protocol")
        try:
            entries = as_list(as_dict(json.loads(stdout)).get("sessions"))
        except json.JSONDecodeError as error:
            raise HarnessError("protocol") from error
        folder = spec.target.options.get(SESSION_DIR_OPTION)
        failed = False
        for entry in map(as_dict, entries):
            path = text_of(entry.get("sessionFile"))
            owned = bool(folder and path and Path(path).parent == Path(folder))
            if not owned and not (
                session.native_id and entry.get("sessionId") == session.native_id
            ):
                continue
            agent_id = text_of(entry.get("id"))
            if not agent_id:
                failed = True
                continue
            stopped, _ = await run_command([self.binary, "stop", agent_id], self.env(spec))
            failed |= stopped != 0
        if failed:
            raise HarnessError("protocol")


class PrimeAgentOrchestrator(OrchestratorRole):
    skill_directories = (".agents/skills",)
    setup_advice = True
    session_env = SESSION_ENV

    @override
    def capabilities(self, version: str) -> OrchestratorCapabilities:
        return OrchestratorCapabilities(
            runs_background_commands=True,
            shell_timeout_s=None,
            sandboxed_shell=False,
            can_receive_push=True,
        )

    @override
    def is_me(self, proc: ProcInfo) -> bool:
        """The session's worker under the daemon: the nearest prime-agent that is not the daemon."""
        if not proc.argv or Path(proc.argv[0]).name != BINARY:
            return False
        return option_value(proc.argv, "--mode") != DAEMON_MODE

    @override
    def modes(
        self, proc: ProcInfo, session: str | None
    ) -> tuple[RuntimeMode | None, InteractionMode | None]:
        return "full-access", None

    @override
    async def push(self, owner: Owner, text: str) -> None:
        if not owner.session:
            raise HarnessError("protocol")
        code, _ = await run_command([BINARY, "send", owner.session, text])
        if code != 0:
            raise HarnessError("protocol")


class PrimeAgentHarness(Harness):
    name = NAME
    worker = PrimeAgentWorker()
    orchestrator = PrimeAgentOrchestrator()

    @override
    def binary(self, environ: Mapping[str, str]) -> str:
        return BINARY

    @override
    def version(self) -> str:
        return installed_version(BINARY)
