from delegate.listing import Bucket
from delegate.output import bucket_json
from delegate.usage import UsageTotals, replace_snapshot, turn_totals
from tests.test_usage import PRICES, usage


def output(total: UsageTotals) -> dict:
    return bucket_json(Bucket(harness="fake", model="full", tasks=1, usage=total))


def test_unknown_reasoning_does_not_render_as_zero() -> None:
    row = output(turn_totals(usage(output=20), PRICES))
    assert row["reasoning_tokens"] is None
    assert row["reasoning_cost_usd"] is None
    assert row["reasoning_output_share"] is None


def test_known_reasoning_cost_and_share() -> None:
    row = output(turn_totals(usage(output=20, reasoning=5), PRICES))
    assert row["reasoning_tokens"] == 5
    assert row["reasoning_cost_usd"] == 0.00005
    assert row["reasoning_output_share"] == 0.25


def test_replacing_unknown_live_usage_can_recover_known_reasoning() -> None:
    unknown = turn_totals(usage(output=20), PRICES)
    known = turn_totals(usage(output=20, reasoning=5), PRICES)
    assert output(unknown + known)["reasoning_tokens"] is None
    replaced = replace_snapshot(unknown + known, unknown, known)
    assert output(replaced)["reasoning_tokens"] == 10
    assert output(replaced)["reasoning_output_share"] == 0.25
