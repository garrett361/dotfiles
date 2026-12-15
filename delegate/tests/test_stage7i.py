from pathlib import Path

from conftest import World

from delegate.config import Target
from delegate.harnesses.prime_agent import PrimeAgentWorker


def test_acp_accepts_environment_options() -> None:
    worker = PrimeAgentWorker("unused")
    target = Target(
        name="example",
        harness="prime-agent",
        model="example",
        options={"provider": "example", "key_env": "EXAMPLE_KEY", "team_env": "EXAMPLE_TEAM"},
    )
    assert all(worker.accepts_option(option) for option in target.options)
    assert not worker.accepts_option("typo")


def test_option_validation_is_shared(world: World) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(
        path.read_text()
        + '\n[targets.bad]\nharness = "fake"\nmodel = "scripted"\noptions = { typo = "x" }\n'
    )
    owner = world.orchestrator()
    checked = owner.dg("config", "check")
    assert checked.code == 5
    assert "targets.bad.options.typo" in str(checked.json)
    caps = owner.dg("capabilities")
    assert "targets.bad.options.typo" in str(caps.json)
    refused = owner.dg("delegate", "bad", input="@say unused")
    assert refused.code == 5
    assert str(path) in refused.json["error"]["message"]
    assert "targets.bad.options.typo" in refused.json["error"]["message"]
    assert world.store.tasks().tasks == ()


def test_capabilities_reports_questions(world: World) -> None:
    owner = world.orchestrator()
    assert owner.dg("capabilities").json["targets"][0]["asks_questions"] is True


def test_answer_without_request_points_to_send(world: World) -> None:
    owner = world.orchestrator()
    task = owner.delegate("@say done")
    world.settled(task)
    result = owner.dg("answer", task, "--option", "x")
    assert result.json["error"]["next"] == f"dg send {task}"


def test_mcp_capabilities_reports_questions(world: World) -> None:
    import asyncio

    from tests.test_mcp import call, connected

    async def scenario() -> None:
        async with connected(world) as client:
            result = await call(client, "capabilities")
            assert result["targets"][0]["asksQuestions"] is True

    asyncio.run(scenario())
