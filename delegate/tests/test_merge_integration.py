import asyncio
import json
from pathlib import Path

import pytest

from delegate.config import Target, check_config
from delegate.harnesses.agy import AgyWorker
from delegate.harnesses.base import EffortDiscoveryError
from delegate.harnesses.prime_agent import PrimeAgentWorker
from delegate.routes.base import RouteEnv
from tests.conftest import World
from tests.test_effort import write_fake_acp_agent
from tests.test_mcp import META_SESSION, SESSION, call, connected


def test_removed_mode_config_names_replacement(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[targets.t]\nharness = "fake"\nmodel = "m"\nignore_mode_ceiling = true\n')
    config, issues = check_config(path, environ={})
    assert config is None
    assert any(
        issue.where == "targets.t.ignore_mode_ceiling" and "mode" in issue.detail
        for issue in issues
    )


@pytest.mark.parametrize("effort", ["high", "low"])
def test_multi_target_effort_validated_before_any_start(world: World, effort: str) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(
        path.read_text()
        + '[targets.limited]\nharness = "fake"\nmodel = "scripted"\noptions = { efforts = "low" }\n'
    )
    owner = world.orchestrator()
    result = owner.dg("delegate", "fake", "limited", "--effort", effort, input="@effort")
    if effort == "high":
        assert result.json["error"]["kind"] == "effort_unsupported"
        assert world.store.tasks().tasks == ()
        assert list((world.store.root / "threads").iterdir()) == []
        assert list((world.store.root / "tasks").iterdir()) == []
    else:
        assert result.json["ok"], result
        for task_id in result.json["task_ids"]:
            assert world.settled(task_id).result == '"low"'


def test_capabilities_effective_mode_respects_inheritance_and_pinning(world: World) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(
        path.read_text()
        + '[targets.pinned]\nharness = "fake"\nmodel = "scripted"\npermissions = "full-access"\n'
    )
    owner = world.orchestrator("--mode", "approval-required")
    targets = {target["name"]: target for target in owner.dg("capabilities").json["targets"]}
    assert targets["fake"]["permissions"]["effective"] == "approval-required"
    assert targets["pinned"]["permissions"]["effective"] == "full-access"


def test_mcp_effective_mode(world: World) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(
        path.read_text().replace(
            'unknown_parent_permissions = "full-access"', 'unknown_parent_permissions = "auto"'
        )
        + '[targets.pinned]\nharness = "fake"\nmodel = "scripted"\npermissions = "full-access"\n'
    )

    async def scenario() -> dict:
        async with connected(world) as client:
            return await call(client, "capabilities", {META_SESSION: SESSION})

    caps = asyncio.run(scenario())
    targets = {target["name"]: target for target in caps["targets"]}
    assert targets["fake"]["permissions"]["effective"] == "auto"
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
    worker = PrimeAgentWorker(binary=str(tmp_path / "absent"))
    for model in ("m1", "m1", "m2", "m2"):
        with pytest.raises(EffortDiscoveryError):
            worker.effort_values(Target(name="t", harness="prime-agent", model=model), RouteEnv())
    assert len(calls) == 2


@pytest.mark.parametrize("ignored", [False, True])
def test_old_target_defaults_and_migrates_mode_without_rewriting(
    tmp_path: Path, ignored: bool
) -> None:
    from delegate.store import Store
    from delegate.types import ThreadId

    fixture = Path(__file__).parent / "fixtures" / "state" / "188c733.json"
    record = json.loads(fixture.read_text())["thread"]
    record["target"]["ignore_mode_ceiling"] = ignored
    record["target"]["mode_limit"] = "auto-accept-edits"
    store = Store(tmp_path)
    folder = store.thread_dir(ThreadId("abcd"))
    folder.mkdir()
    path = folder / "thread.json"
    path.write_text(json.dumps(record))
    before = path.read_bytes()
    thread = store.thread(ThreadId("abcd"))
    assert thread.target.effort is None
    assert thread.target.permissions == ("auto-accept-edits" if ignored else None)
    assert thread.limits.max_permissions == "auto-accept-edits"
    assert path.read_bytes() == before
