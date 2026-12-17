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


def test_mixed_reasoning_cost_text_agrees_with_json() -> None:
    from types import SimpleNamespace

    from delegate.config import Config
    from delegate.listing import Bucket
    from delegate.output import bucket_json, usage_row
    from delegate.usage import UsageTotals

    bucket = Bucket(
        harness="fake",
        model="model",
        tasks=1,
        usage=UsageTotals(
            turns=2,
            reasoning_tokens=10,
            reasoning_cost_usd=0.0001,
            unknown_reasoning_turns=1,
            unpriced_reasoning_turns=1,
        ),
    )
    text = usage_row(SimpleNamespace(config=Config()), "mixed", bucket)
    assert bucket_json(bucket)["reasoning_cost_usd"] is None
    assert "unknown reasoning-cost" in text
