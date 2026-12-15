import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from delegate.harnesses import acp
from delegate.harnesses.prime_agent import PrimeAgentWorker
from delegate.types import TurnEnded
from tests.test_acp_lifecycle import session_for


def recording(name: str, harness: str = "prime-agent") -> list[dict]:
    path = Path(__file__).parent / "fixtures" / harness / f"{name}.jsonl"
    return [json.loads(line)["frame"] for line in path.read_text().splitlines()[1:]]


@pytest.mark.parametrize("name", ["same-cell", "new-cell"])
def test_reawaited_command_settles(tmp_path: Path, name: str) -> None:
    async def run() -> None:
        session = session_for(tmp_path)
        session.worker = PrimeAgentWorker()
        turn = acp.Turn("t", None)
        turn.open = 1
        session.turn = turn
        for frame in recording(name):
            if frame.get("method") == "session/update":
                update = frame["params"]["update"]
                session.update(update)
                if update.get("sessionUpdate") == "tool_call_update":
                    assert turn.background_pending or update.get("status") == "in_progress"
            elif frame.get("result", {}).get("stopReason"):
                session.conn = SimpleNamespace(send_request=AsyncMock(return_value=frame["result"]))
                await session.run_prompt(turn, "run")
        assert turn.done.is_set()
        events = []
        while not session.queue.empty():
            events.append(session.queue.get_nowait())
        assert sum(isinstance(event, TurnEnded) for event in events) == 1

    asyncio.run(run())
