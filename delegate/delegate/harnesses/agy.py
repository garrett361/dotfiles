"""Antigravity's agy: its command, capabilities and orchestrator role."""

import asyncio
import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path

from typing_extensions import override

from delegate.harnesses.acp import (
    AcpSession,
    AcpWorker,
    Json,
    PromptSteering,
    as_dict,
    as_list,
    text_of,
)
from delegate.harnesses.base import (
    Harness,
    OrchestratorCapabilities,
    OrchestratorRole,
    ProcInfo,
    SessionSpec,
    Steering,
    WorkerCapabilities,
)
from delegate.model import Owner
from delegate.routes.base import RouteEnv
from delegate.types import (
    Billing,
    HarnessError,
    HarnessFailed,
    InteractionMode,
    RuntimeMode,
)

NAME = "agy"
BINARY = "agy"
CONVERSATION_ENV = "ANTIGRAVITY_CONVERSATION_ID"
LANGUAGE_SERVER_ENV = "ANTIGRAVITY_LS_ADDRESS"
BASE_URL_ENV = "GOOGLE_GEMINI_BASE_URL"
KEY_ENV = "GEMINI_API_KEY"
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
AUTO_MODE = "auto"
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
WORKER_MODES: tuple[RuntimeMode, ...] = ("approval-required", "auto-accept-edits", "full-access")
COMMAND_TIMEOUT_S = 30.0


def parse_version(text: str) -> tuple[int, int, int] | None:
    found = VERSION.search(text)
    if found is None:
        return None
    return int(found.group(1)), int(found.group(2)), int(found.group(3))


def session_mode(
    runtime: RuntimeMode, interaction: InteractionMode, available: Sequence[str]
) -> str:
    """T3's rewrite: agy rejects yolo and auto_edit, so those run in default and dg decides."""
    if interaction == PLAN_MODE and PLAN_MODE in available:
        return PLAN_MODE
    if runtime == AUTO_MODE and AUTO_MODE in available:
        return AUTO_MODE
    return DEFAULT_MODE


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

    harness = NAME

    def __init__(self, binary: str = BINARY) -> None:
        super().__init__(binary)

    @override
    def argv(self, spec: SessionSpec) -> list[str]:
        folder = data_dir(spec)
        if folder is None:
            return [self.binary, "acp"]
        if spec.route.api_key is not None:
            ensure_key_settings(folder)
        return [self.binary, "acp", "--gemini-dir", str(folder)]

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
        return "api" if route.api_key is not None else "subscription"

    @override
    def client_capabilities(self) -> Json:
        return {**super().client_capabilities(), "elicitation": {"form": {}}}

    @override
    async def authenticate(self, session: AcpSession) -> None:
        methods = [as_dict(m).get("id") for m in as_list(session.info.get("authMethods"))]
        if session.spec.route.api_key is not None and API_KEY_AUTH in methods:
            await session.request("authenticate", {"methodId": API_KEY_AUTH})

    @override
    def capabilities(self, version: str) -> WorkerCapabilities:
        return WorkerCapabilities(
            can_ask_questions=True,
            can_request_approval=True,
            can_resume=True,
            modes=WORKER_MODES,
            can_plan=True,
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
        """Set agy's session mode as T3 does, then the target's model if it is not current."""
        spec = session.spec
        modes = as_dict(session.started.get("modes"))
        available = [text_of(as_dict(m).get("id")) for m in as_list(modes.get("availableModes"))]
        wanted = session_mode(spec.runtime_mode, spec.interaction_mode, available)
        if wanted != modes.get("currentModeId") and wanted in available:
            params = {"sessionId": session.native_id, "modeId": wanted}
            await session.request("session/set_mode", params)
        await self.select_model(session)

    async def select_model(self, session: AcpSession) -> None:
        model = session.spec.target.model
        options = [as_dict(o) for o in as_list(session.started.get("configOptions"))]
        option = next((o for o in options if o.get("id") == MODEL_CONFIG), {})
        values = [text_of(as_dict(c).get("value")) for c in as_list(option.get("options"))]
        models = as_dict(session.started.get("models"))
        ids = [text_of(as_dict(m).get("modelId")) for m in as_list(models.get("availableModels"))]
        if model in (option.get("currentValue"), models.get("currentModelId")):
            return
        if model in values:
            params = {"sessionId": session.native_id, "configId": MODEL_CONFIG, "value": model}
            await session.request("session/set_config_option", params)
        elif model in ids:
            await session.request(
                "session/set_model", {"sessionId": session.native_id, "modelId": model}
            )
        else:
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
    def stop_failure(self, stops: Sequence[str]) -> HarnessFailed | None:
        """agy stops with refusal only on an exhausted quota (T3: AntigravityTurnOutcome.ts)."""
        return HarnessFailed(kind="usage_limit") if "refusal" in stops else None


def flag(argv: tuple[str, ...], name: str) -> str | None:
    if name in argv[:-1]:
        return argv[argv.index(name) + 1]
    return None


class AgyOrchestrator(OrchestratorRole):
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
    def session_id(self, environ: Mapping[str, str]) -> str | None:
        return environ.get(CONVERSATION_ENV)

    @override
    def modes(self, proc: ProcInfo) -> tuple[RuntimeMode | None, InteractionMode | None]:
        """Only startup flags show agy's mode; default mode asks before acting, as T3 maps it."""
        if SKIP_PERMISSIONS in proc.argv:
            return "full-access", "default"
        mode = flag(proc.argv, "--mode")
        interaction: InteractionMode = "plan" if mode == PLAN_MODE else "default"
        return STARTUP_MODES.get(mode or "", "approval-required"), interaction

    @override
    async def push(self, owner: Owner, text: str) -> None:
        """agentapi send-message, which needs the agy shell's server address and token."""
        if not owner.session or not os.environ.get(LANGUAGE_SERVER_ENV):
            raise HarnessError("protocol")
        process = await asyncio.create_subprocess_exec(
            BINARY,
            "agentapi",
            "send-message",
            owner.session,
            text,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            code = await asyncio.wait_for(process.wait(), COMMAND_TIMEOUT_S)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise HarnessError("protocol") from None
        if code != 0:
            raise HarnessError("protocol")


@cache
def installed_version(binary: str) -> str:
    try:
        found = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return found.stdout.strip()


class AgyHarness(Harness):
    name = NAME
    speaks = ("gemini",)
    worker = AgyWorker()
    orchestrator = AgyOrchestrator()

    @override
    def version(self) -> str:
        return installed_version(BINARY)
