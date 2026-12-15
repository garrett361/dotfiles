from pathlib import Path
from types import SimpleNamespace

from conftest import World
from test_claude import fed
from test_codex_replay import SCENARIOS, spec

from delegate.harnesses.claude import LimitInfo
from delegate.harnesses.codex import CodexSession


def test_codex_retains_plan_windows(tmp_path: Path) -> None:
    session = CodexSession(SimpleNamespace(pid=1), spec(SCENARIOS["start"], tmp_path, {}))
    session.rate_limits({"rateLimits": {"primary": {"usedPercent": 100, "resetsAt": 1900000000}}})
    assert session.plan_state[0].used_percent == 100
    assert session.plan_state[0].reset_at == 1900000000


def test_claude_retains_overage_without_an_active_turn(tmp_path: Path) -> None:
    session, _ = fed(tmp_path)
    session.on_limit(
        LimitInfo(
            status="allowed", rateLimitType="seven_day", resetsAt=1900000000, isUsingOverage=True
        )
    )
    assert session.plan_state[0].overage is True
    assert session.plan_state[0].window == "seven_day"


def test_plan_state_is_visible_to_routing_callers(world: World) -> None:
    from delegate.types import PlanWindow

    world.store.save_plan(
        "fake", (PlanWindow(window="weekly", status="exhausted", reset_at=1900000000),), 100
    )
    owner = world.orchestrator()
    for command in ("capabilities", "usage"):
        result = owner.dg(command)
        assert result.json["plans"]["fake"]["windows"][0]["status"] == "exhausted"
        assert result.json["plans"]["fake"]["observed_at"] == 100
