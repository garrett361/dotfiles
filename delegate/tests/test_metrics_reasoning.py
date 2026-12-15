from pathlib import Path

import pytest

from delegate.harnesses.acp import Turn
from delegate.harnesses.codex import usage_of
from delegate.harnesses.codex_protocol import TokenBreakdown
from delegate.routes.gemini_translator import gemini_stream, usage_metadata
from tests.test_acp_lifecycle import session_for


@pytest.mark.parametrize("reports", [[{"thoughtTokens": None}], [{"thoughtTokens": 5}, {}]])
def test_acp_missing_reasoning_is_unknown(tmp_path: Path, reports: list[dict]) -> None:
    session = session_for(tmp_path)
    turn = Turn("t", None)
    turn.reports = [{"usage": {"inputTokens": 1, **report}} for report in reports]
    usage = session.usage(turn)
    assert usage is not None
    assert usage.reasoning_tokens is None


def test_translator_preserves_reported_zero_reasoning() -> None:
    metadata = usage_metadata({"completion_tokens_details": {"reasoning_tokens": 0}})
    assert metadata.get("thoughtsTokenCount") == 0
    assert "thoughtsTokenCount" not in usage_metadata({"completion_tokens": 5})


def test_codex_accepts_unreported_reasoning() -> None:
    tokens = TokenBreakdown(inputTokens=1, cachedInputTokens=0, outputTokens=2)
    assert usage_of(tokens, "model", "subscription").reasoning_tokens is None


def test_stream_preserves_provider_model_identity() -> None:
    frames = list(gemini_stream([b'data: {"model":"actual","choices":[]}'], False))
    assert frames[-1].get("modelVersion") == "actual"
