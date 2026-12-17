from pathlib import Path

from conftest import World


def test_claude_send_uses_no_id_wait(tmp_path: Path) -> None:
    from delegate.config import Config
    from delegate.harnesses.claude import ClaudeHarness
    from delegate.machine import Sent
    from delegate.model import Owner
    from delegate.output import Context, reply_outcome
    from delegate.owner import proc_ref
    from delegate.store import Store
    from delegate.types import TaskId

    owner = Owner(proc=proc_ref(), harness="claude", session="s", parent_thread=None)
    ctx = Context(
        environ={},
        config=Config(),
        store=Store(tmp_path),
        harnesses={"claude": ClaudeHarness(tmp_path)},
    )
    result = reply_outcome(
        ctx, owner, Sent(delivery="steer", outcome="steered", task_id=TaskId("abcd"))
    )
    assert result.envelope["next"].strip() == "dg wait"


def test_ls_help_explains_spilled_results(world: World) -> None:
    result = world.orchestrator().dg("ls", "--help", "--verbose", json_output=False)
    assert "Read large results from the file at result_path" in result.stdout


def test_mixed_usage_total_keeps_priced_spend(world: World) -> None:
    from dataclasses import replace

    from delegate.usage import UsageTotals

    owner = world.orchestrator()
    for usage in (
        UsageTotals(turns=1, unpriced_turns=1),
        UsageTotals(turns=1, cost_usd=0.005, notional_usd=0.01),
    ):
        task_id = owner.delegate("@say done")
        task = world.settled(task_id)
        world.store.save(replace(task, usage=usage))
    text = owner.dg("usage", json_output=False).stdout
    total = next(line for line in text.splitlines() if line.startswith("total"))
    assert "$0.0050+unpriced real" in total
    assert "$0.0100+unpriced notional" in total
