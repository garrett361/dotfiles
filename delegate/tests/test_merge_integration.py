from pathlib import Path

import pytest

from delegate.config import Target
from delegate.harnesses.agy import AgyWorker
from delegate.harnesses.base import EffortDiscoveryError
from delegate.harnesses.prime_agent import PrimeAgentWorker
from delegate.routes.base import RouteEnv
from tests.conftest import World
from tests.test_effort import write_fake_acp_agent


@pytest.mark.parametrize("effort", ["high", "low"])
def test_multi_target_effort_validated_before_any_start(world: World, effort: str) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(
        path.read_text()
        + '[targets.limited]\nharness = "fake"\nmodel = "scripted"\noptions = { efforts = "low" }\n'
    )
    owner = world.orchestrator()
    result = owner.dg("start", "fake", "limited", "--effort", effort, input="@effort")
    if effort == "high":
        assert result.error["kind"] == "effort_unsupported"
        assert world.store.tasks().tasks == ()
        assert list((world.store.root / "threads").iterdir()) == []
        assert list((world.store.root / "tasks").iterdir()) == []
    else:
        assert result.code == 0, result
        for task_id in [row["task_id"] for row in result.records]:
            assert world.settled(task_id).result == '"low"'


def test_capabilities_effective_mode_respects_inheritance_and_pinning(world: World) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(
        path.read_text()
        + '[targets.pinned]\nharness = "fake"\nmodel = "scripted"\npermissions = "full-access"\n'
    )
    owner = world.orchestrator("--mode", "approval-required")
    targets = {target["name"]: target for target in owner.dg("capabilities").payload["targets"]}
    assert targets["fake"]["permissions"]["effective"] == "approval-required"
    assert targets["pinned"]["permissions"]["effective"] == "full-access"


def test_agy_missing_model_options_refuses_unchecked(tmp_path: Path) -> None:
    agent = tmp_path / "agent"
    write_fake_acp_agent(agent, tmp_path / "log")
    agent.write_text(agent.read_text().replace('res = {"configOptions": opts(model)}', "res = {}"))
    worker = AgyWorker(binary=str(agent))
    target = Target(name="second", harness="agy", model="model-b")
    with pytest.raises(EffortDiscoveryError):
        worker.effort_values(target, RouteEnv())


def test_neon_advertised_efforts_pass_through(tmp_path: Path) -> None:
    agent = tmp_path / "agent"
    write_fake_acp_agent(agent, tmp_path / "log")
    agent.write_text(
        agent.read_text().replace(
            '"model-b": ["low", "medium", "high", "xhigh"]',
            '"gemini-4-neon": ["low", "medium", "high", "xhigh"]',
        )
    )
    worker = AgyWorker(binary=str(agent))
    target = Target(name="neon", harness="agy", model="gemini-4-neon")
    assert worker.effort_values(target, RouteEnv()) == ("low", "medium", "high", "xhigh")


def test_prime_failure_memo_is_per_provider_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import prime_agent

    calls = []

    async def fail(*args: object, **kwargs: object) -> None:
        calls.append(args)
        raise EffortDiscoveryError("unavailable")

    monkeypatch.setattr(prime_agent, "probe_acp", fail)
    from delegate.registry import prime_probe

    worker = PrimeAgentWorker(binary=str(tmp_path / "absent"), probe=prime_probe)
    for model in ("m1", "m1", "m2", "m2"):
        with pytest.raises(EffortDiscoveryError):
            worker.effort_values(Target(name="t", harness="prime-agent", model=model), RouteEnv())
    assert len(calls) == 2
