"""The routes: the per-user translator's lifecycle, its health, and refusals while it is down."""

from dataclasses import replace
from pathlib import Path

from delegate.config import Limits, Target
from delegate.delegate import DelegateRequest, resolve_modes
from delegate.harnesses.base import WorkerCapabilities
from delegate.types import Refusal
from tests.conftest import World

TRANSLATED = (
    "[routes.gt]\n"
    'kind = "gemini-translator"\n'
    'upstream = "http://127.0.0.1:9"\n'
    'key_env = "EXAMPLE_API_KEY"\n'
    'models = { "gemini-x" = "upstream-x" }\n'
    "[targets.translated]\n"
    'harness = "fake"\n'
    'route = "gt"\n'
    'model = "scripted"\n'
)


def add_config(world: World, text: str) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(config.read_text() + text)


def test_delegating_on_a_stopped_translator_refuses_with_its_start_command(world: World) -> None:
    add_config(world, TRANSLATED)
    orchestrator = world.orchestrator("--mode", "full-access", env={"EXAMPLE_API_KEY": "k"})
    ran = orchestrator.dg("delegate", "translated", "--title", "t", input="@say hi")
    assert ran.code != 0, ran
    assert ran.json["error"]["kind"] == "route_down"
    assert ran.json["error"]["next"] == "dg route start gt"
    assert list(world.store.tasks().tasks) == []


def full_access_only() -> WorkerCapabilities:
    return WorkerCapabilities(
        can_ask_questions=False,
        can_request_approval=False,
        can_resume=False,
        modes=("full-access",),
        can_plan=False,
    )


def test_a_full_access_only_worker_needs_ignore_mode_ceiling() -> None:
    request = DelegateRequest(brief="b", title="t", cwd=Path())
    target = Target(name="pa", harness="pa", model="m")
    caps = full_access_only()
    refused = resolve_modes(request, target, ("auto", "default"), Limits(), caps)
    assert refused == Refusal(
        kind="mode_unsupported", fields={"mode": "approval-required", "supported": "full-access"}
    )
    exempt = replace(target, ignore_mode_ceiling=True)
    assert resolve_modes(request, exempt, ("auto", "default"), Limits(), caps) == (
        "full-access",
        "default",
    )
