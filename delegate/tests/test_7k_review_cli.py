from pathlib import Path


def test_claude_send_uses_no_id_wait(tmp_path: Path) -> None:
    from delegate.cli import Context, reply_outcome
    from delegate.config import Config
    from delegate.harnesses.claude import ClaudeHarness
    from delegate.machine import Sent
    from delegate.model import Owner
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
    result = reply_outcome(ctx, owner, Sent(delivery="steered", task_id=TaskId("abcd")))
    assert result.envelope["next"].strip() == "dg wait"
