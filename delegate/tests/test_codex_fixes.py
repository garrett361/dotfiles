"""Regressions for Codex process and protocol boundaries."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from test_codex import session_spec

from delegate.harnesses.codex import CodexSession
from delegate.routes.base import RouteEnv
from delegate.types import HarnessError, HarnessFailed, NativeSessionId


@pytest.mark.parametrize(
    "failure", [ValueError(), RecursionError(), OSError(), HarnessError("crashed")]
)
def test_reader_failure_closes_future_requests(tmp_path: Path, failure: Exception) -> None:
    async def check() -> None:
        process = Mock()
        process.stdout.readline = AsyncMock(side_effect=failure)
        session = CodexSession(process, session_spec(RouteEnv(), tmp_path))
        session.native_id = NativeSessionId("thread")
        session.send = AsyncMock()
        await session.read()
        kind = "crashed" if isinstance(failure, HarnessError) else "protocol"
        assert await session.queue.get() == HarnessFailed(kind=kind)
        with pytest.raises(HarnessError) as raised:
            await asyncio.wait_for(session.prompt("again", None), 0.1)
        assert raised.value.kind == kind
        assert not session.calls
        session.send.assert_not_called()

    asyncio.run(check())
