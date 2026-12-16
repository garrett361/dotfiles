"""Antigravity's agy: its command, capabilities and orchestrator role."""

import asyncio
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from typing_extensions import override

from delegate.config import Target
from delegate.harnesses.acp import (
    AcpSession,
    AcpWorker,
    Disposition,
    Json,
    PromptSteering,
    as_dict,
    as_list,
    installed_version,
    option_value,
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
    SessionSpec,
    Steering,
    WorkerCapabilities,
    writable_roots,
)
from delegate.model import Owner
from delegate.routes.base import RouteEnv
from delegate.types import (
    RUNTIME_MODES,
    Billing,
    Effort,
    HarnessError,
    HarnessFailed,
    InteractionMode,
    LoginState,
    RuntimeMode,
)

NAME = "agy"
BINARY = "agy"
CONVERSATION_ENV = "ANTIGRAVITY_CONVERSATION_ID"
META_CONVERSATION = "antigravity.google/conversation_id"
LANGUAGE_SERVER_ENV = "ANTIGRAVITY_LS_ADDRESS"
BASE_URL_ENV = "GOOGLE_GEMINI_BASE_URL"
KEY_ENV = "GEMINI_API_KEY"
PROBE_KEY = "probe"
PROBE_URL = "http://127.0.0.1:1"
STATE_ENV = "DG_STATE_DIR"
DEFAULT_STATE = Path("~/.local/state/delegate")
DATA_OPTION = "gemini_dir"
APP_FOLDER = "antigravity-cli"
SETTINGS_FILE = "settings.json"
KEY_PROVIDER = {"modelProvider": "gemini"}
API_KEY_AUTH = "gemini-api-key"
QUESTION_PREFIX = "interaction_"
DEFAULT_MODE = "default"
PLAN_MODE = "plan"
NATIVE_MODES: Mapping[RuntimeMode, str] = {
    "approval-required": "default",
    "auto-accept-edits": "auto_edit",
    "auto": "auto",
    "full-access": "yolo",
}
MODEL_CONFIG = "model"
STEERING_RELEASE = (1, 5, 0)
VERSION = re.compile(r"(?:v|agy_acp_server_)?(\d+)\.(\d+)\.(\d+)")
SKILL_FOLDERS = ("skills", "config/skills", "antigravity-cli/skills")
SKILL_FILE = "SKILL.md"
SKIP_PERMISSIONS = "--dangerously-skip-permissions"
STARTUP_MODES: Mapping[str, RuntimeMode] = {
    "accept-edits": "auto-accept-edits",
    "auto": "auto",
    "plan": "approval-required",
}


def parse_version(text: str) -> tuple[int, int, int] | None:
    found = VERSION.search(text)
    if found is None:
        return None
    return int(found.group(1)), int(found.group(2)), int(found.group(3))


def session_mode(runtime: RuntimeMode, interaction: InteractionMode) -> str:
    return PLAN_MODE if interaction == PLAN_MODE else NATIVE_MODES[runtime]


def data_dir(spec: SessionSpec) -> Path | None:
    """agy's data folder for this worker: the target's, or dg's own when the route holds the key."""
    named = spec.target.options.get(DATA_OPTION)
    if named:
        return Path(named).expanduser()
    if spec.route.api_key is None:
        return None
    return Path(spec.env.get(STATE_ENV) or DEFAULT_STATE).expanduser() / NAME


def ensure_key_settings(folder: Path) -> None:
    """Point a dg-owned data folder at the Gemini API key provider, as the probe's setup did."""
    settings = folder / APP_FOLDER / SETTINGS_FILE
    if settings.exists():
        return
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps(KEY_PROVIDER))


class AgyWorker(AcpWorker):
    """agy acp: modes from session/new, client-side approvals, questions as form elicitations."""

    scratch_roots_at_open = True
    credential_names = (KEY_ENV,)
    option_names = frozenset({DATA_OPTION})
    inactivity_timeout_s = 15 * 60.0
    final_usage_covers_turn = True
    tools_outlive_prompt = True

    harness = NAME

    def __init__(self, binary: str = BINARY) -> None:
        super().__init__(binary)
        self._probed: dict[str, tuple[Effort, ...]] | EffortDiscoveryError | None = None

    def catalog(self) -> dict[str, tuple[Effort, ...]]:
        """Per-model accepted thought_level values, probed offline via ACP and cached."""
        if self._probed is not None:
            if isinstance(self._probed, EffortDiscoveryError):
                raise self._probed
            return self._probed
        version = installed_version(self.binary) if self.binary == BINARY else ""

        def run() -> dict[str, tuple[Effort, ...]] | None:
            folder = Path(tempfile.mkdtemp(dir="/tmp", prefix="dgagy-"))
            try:
                ensure_key_settings(folder)
                env = {
                    **{k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ},
                    KEY_ENV: PROBE_KEY,
                    BASE_URL_ENV: PROBE_URL,
                }
                argv = [self.binary, "acp", "--gemini-dir", str(folder)]
                return asyncio.run(
                    probe_acp(argv, env=env, cwd=folder, auth_method=API_KEY_AUTH, all_models=True)
                )
            finally:
                shutil.rmtree(folder, ignore_errors=True)

        try:
            found = probe_cached(NAME, version, run)
        except EffortDiscoveryError as error:
            self._probed = error
            raise
        self._probed = found or {}
        return self._probed

    @override
    def effort_values(self, target: Target, route: RouteEnv) -> tuple[Effort, ...] | None:
        values = self.catalog().get(target.model)
        if values is None:
            raise EffortDiscoveryError(f"{target.model}: configOptions")
        return values

    @override
    def argv(self, spec: SessionSpec) -> list[str]:
        folder = data_dir(spec)
        roots = [arg for root in writable_roots(spec) for arg in ("--add-dir", root)]
        if folder is None:
            return [self.binary, "acp", *roots]
        if spec.route.api_key is not None:
            ensure_key_settings(folder)
        return [self.binary, "acp", "--gemini-dir", str(folder), *roots]

    @override
    def env(self, spec: SessionSpec) -> dict[str, str]:
        env = super().env(spec)
        if spec.route.base_url is not None:
            env[BASE_URL_ENV] = spec.route.base_url
        if spec.route.api_key is not None:
            env[KEY_ENV] = spec.route.api_key
        return env

    @override
    def billing(self, route: RouteEnv) -> Billing:
        return "metered"

    @override
    def client_capabilities(self) -> Json:
        return {**super().client_capabilities(), "elicitation": {"form": {}}}

    @override
    async def authenticate(self, session: AcpSession) -> None:
        methods = [as_dict(m).get("id") for m in as_list(session.info.get("authMethods"))]
        if session.spec.route.api_key is not None and API_KEY_AUTH in methods:
            await session.request("authenticate", {"methodId": API_KEY_AUTH})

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
            can_ask_questions=True,
            can_request_approval=True,
            can_resume=True,
            modes=RUNTIME_MODES,
            can_plan=True,
            can_steer="session",
        )

    @override
    def visible_skills(self) -> frozenset[str]:
        home = Path("~/.gemini").expanduser()
        return frozenset(
            found.parent.name
            for folder in SKILL_FOLDERS
            for found in (home / folder).glob(f"*/{SKILL_FILE}")
        )

    @override
    async def configure(self, session: AcpSession) -> None:
        """Select the advertised native mode, then the target model."""
        spec = session.spec
        modes = as_dict(session.started.get("modes"))
        available = [text_of(as_dict(m).get("id")) for m in as_list(modes.get("availableModes"))]
        wanted = session_mode(spec.runtime_mode, spec.interaction_mode)
        if spec.interaction_mode != PLAN_MODE and wanted not in available:
            wanted = DEFAULT_MODE
            session.permission_policy = lambda tool: self.missing_native_mode_permission(
                session.spec, tool
            )
        if wanted not in available:
            raise HarnessError("protocol", wanted)
        if wanted != modes.get("currentModeId"):
            params = {"sessionId": session.native_id, "modeId": wanted}
            await session.request("session/set_mode", params)
        options = await self.select_model(session)
        await set_effort(session, options)

    async def select_model(self, session: AcpSession) -> list[Json]:
        model = session.spec.target.model
        options = [as_dict(o) for o in as_list(session.started.get("configOptions"))]
        option = next((o for o in options if o.get("id") == MODEL_CONFIG), {})
        values = [text_of(as_dict(c).get("value")) for c in as_list(option.get("options"))]
        if model == option.get("currentValue"):
            return options
        if model in values:
            params = {"sessionId": session.native_id, "configId": MODEL_CONFIG, "value": model}
            reply = await session.request("session/set_config_option", params)
            return [as_dict(o) for o in as_list(as_dict(reply).get("configOptions"))]
        raise HarnessError("protocol", model)

    @override
    def steering(self, session: AcpSession) -> Steering | None:
        version = parse_version(text_of(as_dict(session.info.get("agentInfo")).get("version")))
        if version is None or version < STEERING_RELEASE:
            return None
        return PromptSteering(session)

    @override
    def is_question(self, tool: Json) -> bool:
        return text_of(tool.get("toolCallId")).startswith(QUESTION_PREFIX)

    @override
    def disposition(self, spec: SessionSpec, tool: Json) -> Disposition:
        return "allow" if spec.runtime_mode == "full-access" else "ask"

    def missing_native_mode_permission(self, spec: SessionSpec, tool: Json) -> Disposition:
        """Remove once API-key agy sessions advertise and implement yolo, auto_edit and auto."""
        if spec.runtime_mode == "auto":
            return "ask"
        return super().disposition(spec, tool)

    @override
    def message_failure(self, text: str) -> HarnessFailed | None:
        banner = re.compile(
            r"There was a network issue connecting to the server, please try again\."
            r"|(?m:^\s*⚠\s*agent executor error:.*Error 5[0-9]{2},)"
        )
        return HarnessFailed(kind="protocol") if banner.search(text) else None

    @override
    def stop_failure(self, stops: Sequence[str]) -> HarnessFailed | None:
        """agy stops with refusal only on an exhausted quota (T3: AntigravityTurnOutcome.ts)."""
        return HarnessFailed(kind="usage_limit") if "refusal" in stops else None


class AgyOrchestrator(OrchestratorRole):
    skill_directories = (".agents/skills",)
    setup_advice = True
    session_env = CONVERSATION_ENV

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
        """The nearest ancestor whose argv[0] is agy: the TUI or print run that owns the shell."""
        return bool(proc.argv) and Path(proc.argv[0]).name == BINARY

    @override
    def modes(
        self, proc: ProcInfo, session: str | None
    ) -> tuple[RuntimeMode | None, InteractionMode | None]:
        """Only startup flags show agy's mode; default mode asks before acting, as T3 maps it."""
        if SKIP_PERMISSIONS in proc.argv:
            return "full-access", "default"
        mode = option_value(proc.argv, "--mode")
        interaction: InteractionMode = "plan" if mode == PLAN_MODE else "default"
        return STARTUP_MODES.get(mode or "", "approval-required"), interaction

    @override
    def meta_session(self, meta: Mapping[str, object]) -> str | None:
        conversation = meta.get(META_CONVERSATION)
        return conversation if isinstance(conversation, str) else None

    @override
    async def push(self, owner: Owner, text: str) -> None:
        """agentapi send-message, which needs the agy shell's server address and token."""
        if not owner.session or not os.environ.get(LANGUAGE_SERVER_ENV):
            raise HarnessError("protocol")
        code, _ = await run_command([BINARY, "agentapi", "send-message", owner.session, text])
        if code != 0:
            raise HarnessError("protocol")


class AgyHarness(Harness):
    name = NAME
    worker = AgyWorker()
    orchestrator = AgyOrchestrator()

    @override
    def binary(self, environ: Mapping[str, str]) -> str:
        return BINARY

    @override
    def version(self) -> str:
        return installed_version(BINARY)
