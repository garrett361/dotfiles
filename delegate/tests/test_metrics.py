import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import World
from support import in_process

from delegate.config import Config, load_config
from delegate.harnesses.acp import Turn
from delegate.harnesses.codex import usage_of
from delegate.harnesses.codex_protocol import TokenBreakdown
from delegate.metrics import Recorder, append, metrics_dir
from delegate.routes.gemini_translator import gemini_stream, usage_metadata
from delegate.store import Store
from delegate.types import Message, ToolCall, TurnEnded, TurnStarted, Usage
from delegate.usage import Price
from tests.test_acp_lifecycle import session_for
from tests.test_store import created


def emit_metric(args: tuple[str, int]) -> None:
    root, number = args
    append(Path(root), "tasks", {"task_id": str(number), "output_tokens": number})


def test_concurrent_append_preserves_complete_private_lines(tmp_path: Path) -> None:
    with ProcessPoolExecutor(max_workers=4) as workers:
        list(workers.map(emit_metric, ((str(tmp_path), n) for n in range(80))))
    path = next((tmp_path / "tasks").glob("*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert sorted(row["output_tokens"] for row in rows) == list(range(80))
    assert path.stat().st_mode & 0o777 == 0o600


def test_metrics_location_precedence(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('metrics_dir = "$EXAMPLE_METRICS"\n')
    configured = tmp_path / "configured"
    config = load_config(path, {"EXAMPLE_METRICS": str(configured)})
    assert metrics_dir(config, tmp_path, {}) == configured
    assert (
        metrics_dir(config, tmp_path, {"DG_METRICS_DIR": str(tmp_path / "env")}) == tmp_path / "env"
    )
    assert metrics_dir(Config(), tmp_path, {}) == tmp_path / "metrics"


def test_recorder_emits_counts_without_content(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    task = created(store)
    recorder = Recorder(tmp_path / "metrics", store, store.thread(task.thread_id), "1.2", "parent")
    usage = Usage(
        harness="fake",
        model="model",
        model_reported="reported",
        billing="metered",
        status="complete",
        input_tokens=20,
        cache_read_tokens=2,
        cache_write_tokens=3,
        output_tokens=10,
        reasoning_tokens=4,
        reported_cost_usd=None,
    )
    prices = {"model": Price(input=1, output=2)}
    recorder.event(TurnStarted(turn_id="turn"), task.id, 3, prices)
    recorder.event(ToolCall(turn_id="turn", name="shell", summary="private"), task.id, 4, prices)
    recorder.event(Message(turn_id="turn", text="private"), task.id, 5, prices)
    recorder.event(TurnEnded(turn_id="turn", outcome="completed", usage=usage), task.id, 6, prices)
    task = replace(task, status="completed", result="private", finished_at=7)
    store.save(task)
    recorder.settled(task, 8)
    recorder.settled(task, 9)
    rows = {}
    for kind in ("tasks", "turns"):
        text = next((tmp_path / "metrics" / kind).glob("*.jsonl")).read_text()
        assert "private" not in text
        assert len(text.splitlines()) == 1
        rows[kind] = json.loads(text)
        assert rows[kind]["reasoning_tokens"] == 4
        assert rows[kind]["reasoning_cost_usd"] == 0.000008
        assert rows[kind]["model_reported"] == "reported"
        assert rows[kind]["tool_calls"] == 1
        assert rows[kind]["parent_task_id"] == "parent"
        assert rows[kind]["task_id"] == f"{rows[kind]['thread_id']}.1"
    assert rows["tasks"]["wall_s"] == 5
    assert rows["turns"]["wall_s"] == 3
    assert rows["tasks"]["started_at"] == "1970-01-01T00:00:02.000Z"
    assert rows["tasks"]["ended_at"] == "1970-01-01T00:00:07.000Z"


def test_reopened_recorder_does_not_duplicate_settled_task(tmp_path: Path) -> None:
    store = Store(tmp_path / "state")
    task = replace(created(store), status="completed")
    store.save(task)
    thread = store.thread(task.thread_id)
    for _ in range(2):
        Recorder(tmp_path / "metrics", store, thread, "1", None).settled(task, 9)
    path = next((tmp_path / "metrics" / "tasks").glob("*.jsonl"))
    assert len(path.read_text().splitlines()) == 1


def test_new_metrics_root_is_private(tmp_path: Path) -> None:
    root = tmp_path / "metrics"
    append(root, "tasks", {"task_id": "a"})
    assert root.stat().st_mode & 0o777 == 0o700


def test_failed_task_append_keeps_measurements_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate import metrics

    store = Store(tmp_path / "state")
    task = replace(created(store), status="completed")
    store.save(task)
    recorder = Recorder(tmp_path / "metrics", store, store.thread(task.thread_id), "1", None)
    usage = Usage(
        harness="fake",
        model="model",
        billing="metered",
        status="complete",
        input_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=0,
        output_tokens=2,
        reasoning_tokens=1,
        reported_cost_usd=0.1,
    )
    recorder.event(TurnEnded(turn_id="t", outcome="completed", usage=usage), task.id, 5, {})
    real_append = metrics.append

    def broken(*args: object) -> None:
        raise OSError("unavailable")

    monkeypatch.setattr(metrics, "append", broken)
    with pytest.raises(OSError):
        recorder.settled(task, 6)
    monkeypatch.setattr(metrics, "append", real_append)
    recorder.settled(task, 7)
    row = json.loads(next((tmp_path / "metrics" / "tasks").glob("*.jsonl")).read_text())
    assert row["output_tokens"] == 2


def test_metrics_version_probe_is_deferred_until_row_write(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import io

    from delegate.supervisor import Supervisor

    store, deps, task = in_process(world, "@say done", lambda: 1.0)
    writing = False

    def version(self: Supervisor) -> str:
        assert writing, "version probe blocked readiness"
        return "recorded-version"

    monkeypatch.setattr(Supervisor, "harness_version", version)

    async def scenario() -> None:
        nonlocal writing
        async with asyncio.TaskGroup() as group:
            shell = Supervisor(store.thread(task.thread_id), deps, group, io.StringIO())
            writing = True
            shell.metrics.settled(replace(task, status="completed"), 2)
            row = json.loads(next((shell.metrics.root / "tasks").glob("*.jsonl")).read_text())
            assert row["harness_version"] == "recorded-version"

    asyncio.run(scenario())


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
