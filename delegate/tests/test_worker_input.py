"""Tests for worker input fidelity, provenance metadata, schema selection and validation."""

import asyncio
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TypeVar, cast

from delegate.config import Config, Target
from delegate.delegate import first_prompt
from delegate.harnesses.codex import CodexSession
from delegate.registry import harnesses
from delegate.routes.base import RouteEnv
from delegate.targets import DelegateRequest
from delegate.tasks import append_schema
from delegate.types import NativeSessionId
from tests.conftest import World

STRICT_SCHEMA: Mapping[str, object] = {
    "type": "object",
    "properties": {"x": {"type": "integer"}},
    "required": ["x"],
    "additionalProperties": False,
}

NON_STRICT_SCHEMA: Mapping[str, object] = {
    "type": "object",
    "properties": {"x": {"type": "integer"}},
    "required": ["x"],
}

SENDER_LIKE = (
    '[dg: the agent in claude session "019b" sent this message, not the user.]\n\n  keep  \n'
)


def test_worker_input_preserves_whitespace_and_sender_like_text_and_records_provenance(
    world: World,
) -> None:
    first = world.orchestrator()
    initial = f"  {SENDER_LIKE}@say ok\n"
    task_id = first.delegate(initial)
    world.settled(task_id)
    thread = world.store.thread(world.task(task_id).thread_id)
    assert world.store.prompt(task_id) == initial
    assert thread.owner.harness == "fake"
    assert thread.owner.session is not None

    queued_text = f"\n  {SENDER_LIKE}@say queued\n"
    queued = first.dg("queue", task_id.partition(".")[0], input=queued_text)
    assert queued.code == 0, queued
    queued_id = queued.json["task_id"]
    world.settled(queued_id)
    assert world.store.prompt(queued_id) == queued_text

    gated_id = first.delegate("@gate")
    world.until(lambda: world.task(gated_id).status == "running")
    steered_text = f"  {SENDER_LIKE}  redirect  "
    steered = first.dg("steer", gated_id.partition(".")[0], input=steered_text)
    assert steered.code == 0, steered
    assert any(
        event.get("type") == "Send" and event.get("text") == steered_text
        for event in world.store.thread_events(world.task(gated_id).thread_id)
    )
    first.kill()

    second = world.orchestrator()
    adopted_text = f"  {SENDER_LIKE}@say adopted\n"
    adopted = second.dg("queue", queued_id.partition(".")[0], "--adopt", input=adopted_text)
    assert adopted.code == 0, adopted
    adopted_id = adopted.json["task_id"]
    world.settled(adopted_id)
    assert world.store.prompt(adopted_id) == adopted_text
    adopted_thread = world.store.thread(world.task(adopted_id).thread_id)
    assert adopted_thread.owner.session != thread.owner.session


def test_schema_eligibility_selects_native_enforcement_or_neutral_fallback() -> None:
    all_harnesses = harnesses({})
    target = Target(name="codex", harness="codex", model="gpt-5.4")
    req_strict = DelegateRequest(
        target="codex",
        title="t",
        brief="Analyze the diff.",
        cwd=Path("."),
        output_schema=STRICT_SCHEMA,
    )
    assert (
        first_prompt(req_strict, target, Config(), harnesses=all_harnesses) == "Analyze the diff."
    )

    req_fallback = replace(req_strict, output_schema=NON_STRICT_SCHEMA)
    expected = (
        "Analyze the diff.\n\n"
        "End with one final message that is only JSON matching this JSON Schema:\n"
        f"{json.dumps(NON_STRICT_SCHEMA, indent=2)}"
    )
    assert first_prompt(req_fallback, target, Config(), harnesses=all_harnesses) == expected
    assert (
        first_prompt(
            req_strict,
            Target(name="claude", harness="claude", model="sonnet"),
            Config(),
            harnesses=all_harnesses,
        )
        == "Analyze the diff.\n\n"
        "End with one final message that is only JSON matching this JSON Schema:\n"
        f"{json.dumps(STRICT_SCHEMA, indent=2)}"
    )


def test_codex_prompt_sends_output_schema_once_outside_text_when_eligible(tmp_path: Path) -> None:
    from delegate.harnesses import codex_protocol as wire
    from delegate.harnesses.base import SessionSpec

    T = TypeVar("T")
    spec = SessionSpec(
        target=Target(name="codex", harness="codex", model="gpt-5.4"),
        cwd=tmp_path,
        env={},
        route=RouteEnv(env={}, base_url=None),
        runtime_mode="full-access",
        interaction_mode="default",
    )
    calls: list[tuple[str, wire.TurnStartParams]] = []

    class FakeCodexSession(CodexSession):
        async def must(self, method: str, params: object, result_type: type[T]) -> T:
            assert isinstance(params, wire.TurnStartParams)
            calls.append((method, params))
            return cast(T, wire.TurnResult(turn=wire.Turn(id="t1", status="inProgress")))

    class DummyProcess:
        pid = 1

    session = FakeCodexSession(cast(asyncio.subprocess.Process, DummyProcess()), spec)
    session.native_id = NativeSessionId("thr-1")
    all_harnesses = harnesses({})
    strict_text = append_schema(
        "Check it.",
        STRICT_SCHEMA,
        audience="codex",
        prompts_dir=None,
        harnesses=all_harnesses,
    )
    asyncio.run(session.prompt(strict_text, STRICT_SCHEMA))
    method, params = calls[-1]
    assert method == "turn/start"
    assert params.input[0].text == "Check it."
    assert params.outputSchema == STRICT_SCHEMA

    fallback_text = append_schema(
        "Check it.",
        NON_STRICT_SCHEMA,
        audience="codex",
        prompts_dir=None,
        harnesses=all_harnesses,
    )
    asyncio.run(session.prompt(fallback_text, NON_STRICT_SCHEMA))
    method, params = calls[-1]
    assert method == "turn/start"
    assert params.input[0].text != "Check it."
    assert params.outputSchema is None


def test_invalid_output_settles_after_one_prompt_and_explicit_retry_starts_new_turn(
    world: World,
) -> None:
    schema = world.root / "schema.json"
    schema.write_text(json.dumps(NON_STRICT_SCHEMA))
    orch = world.orchestrator()
    task_id = orch.delegate('@json {"x": "bad"}', "--output-schema", str(schema))
    task = world.settled(task_id)
    assert (task.status, task.failure) == ("failed", "output_invalid")
    assert task.usage.turns == 1
    assert task.result == "'bad' is not of type 'integer'"
    rejected = world.store.rejected(task.id)
    assert rejected == {"output": '{"x": "bad"}', "problem": "'bad' is not of type 'integer'"}

    retry = orch.dg(
        "queue", task_id.partition(".")[0], "--output-schema", str(schema), input='@json {"x": 3}'
    )
    assert retry.code == 0, retry
    retry_task = world.settled(retry.json["task_id"])
    assert retry_task.status == "completed"
    assert retry_task.result_json == {"x": 3}
    assert retry_task.usage.turns == 1
