"""agy's and prime-agent's declared capabilities, orchestrator roles, and the ACP client's rules."""

import asyncio
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from delegate.harnesses.acp import (
    disposition,
    error_failure,
    form_answer,
    form_fields,
    option_for,
    reset_at,
)
from delegate.harnesses.agy import AgyHarness, AgyWorker, session_mode
from delegate.harnesses.base import ProcInfo
from delegate.harnesses.prime_agent import PrimeAgentHarness
from delegate.model import Owner
from delegate.types import Answer, HarnessError, HarnessFailed, ProcRef

AGY = AgyHarness()
PRIME_AGENT = PrimeAgentHarness()
NOW = 1_000.0


def proc(*argv: str) -> ProcInfo:
    return ProcInfo(pid=1, started=0.0, argv=argv, exe="")


def owner(session: str | None) -> Owner:
    ref = ProcRef(pid=1, start_key="k", host="h", started=0.0)
    return Owner(proc=ref, harness=None, parent_thread=None, session=session)


def test_agy_capabilities_match_its_probe() -> None:
    worker = AGY.worker.capabilities("1.5.31")
    assert (worker.can_ask_questions, worker.can_request_approval, worker.can_resume) == (
        True,
        True,
        True,
    )
    assert worker.modes == ("approval-required", "auto-accept-edits", "auto", "full-access")
    assert worker.can_plan
    orchestrator = AGY.orchestrator.capabilities("1.5.31")
    assert orchestrator.can_receive_push and not orchestrator.sandboxed_shell


def test_prime_agent_capabilities_match_its_probe() -> None:
    worker = PRIME_AGENT.worker.capabilities("0.10.8")
    assert (worker.can_ask_questions, worker.can_request_approval, worker.can_resume) == (
        False,
        False,
        False,
    )
    assert worker.modes == ("full-access",) and not worker.can_plan
    orchestrator = PRIME_AGENT.orchestrator.capabilities("0.10.8")
    assert orchestrator.can_receive_push and not orchestrator.sandboxed_shell


def test_agy_steers_by_prompt_only_from_1_5_0() -> None:
    worker = AgyWorker()
    for version, steers in (("1.4.9", False), ("1.5.0", True), ("agy_acp_server_1.5.31", True)):
        session = SimpleNamespace(info={"agentInfo": {"version": version}})
        assert (worker.steering(session) is not None) == steers, version


@pytest.mark.parametrize(
    ("runtime", "interaction", "expected"),
    [
        ("full-access", "default", "yolo"),
        ("auto-accept-edits", "default", "auto_edit"),
        ("auto", "default", "auto"),
        ("approval-required", "default", "default"),
        ("full-access", "plan", "plan"),
    ],
)
def test_agy_session_mode_names_the_native_mode(
    runtime: str, interaction: str, expected: str
) -> None:
    assert session_mode(runtime, interaction) == expected


def test_orchestrators_know_their_own_processes() -> None:
    assert AGY.orchestrator.is_me(proc("/opt/bin/agy", "--settings", "{}"))
    assert not AGY.orchestrator.is_me(proc("/opt/bin/agyx"))
    assert PRIME_AGENT.orchestrator.is_me(proc("/opt/releases/0.10.8/prime-agent", "worker"))
    daemon = proc("/opt/prime-agent", "--mode", "daemon", "--daemon-socket", "/tmp/d.sock")
    assert not PRIME_AGENT.orchestrator.is_me(daemon)
    assert AGY.orchestrator.session_env == "ANTIGRAVITY_CONVERSATION_ID"
    session = "PRIME_AGENT_INTERNAL_DAEMON_WORKER_ACTIVE_SESSION_ID"
    assert PRIME_AGENT.orchestrator.session_env == session


def test_prime_agent_names_the_shared_daemon() -> None:
    daemon = proc("/opt/prime-agent", "--mode", "daemon", "--daemon-socket", "/tmp/d.sock")
    client = proc("/opt/prime-agent", "--mode", "acp", "--model", "m")
    assert PRIME_AGENT.orchestrator.daemon(daemon.argv)
    assert not PRIME_AGENT.orchestrator.daemon(client.argv)
    assert not PRIME_AGENT.orchestrator.daemon(proc("/opt/bin/agyx").argv)


def test_an_agy_mcp_call_names_its_conversation_in_meta() -> None:
    conversation = "4d1524eb-0000-4000-8000-000000000000"
    meta = {
        "antigravity.google/conversation_id": conversation,
        "antigravity.google/root_conversation_id": "root",
    }
    assert AGY.orchestrator.meta_session(meta) == conversation
    assert AGY.orchestrator.meta_session({"antigravity.google/conversation_id": 1}) is None
    assert PRIME_AGENT.orchestrator.meta_session(meta) is None


def test_agy_orchestrator_mode_comes_from_its_startup_flags() -> None:
    def modes(found: ProcInfo) -> tuple[str | None, str | None]:
        return AGY.orchestrator.modes(found, "conversation")

    assert modes(proc("agy")) == ("approval-required", "default")
    assert modes(proc("agy", "--mode", "accept-edits")) == ("auto-accept-edits", "default")
    assert modes(proc("agy", "--mode", "plan")) == ("approval-required", "plan")
    assert modes(proc("agy", "--dangerously-skip-permissions")) == ("full-access", "default")
    worker = proc("prime-agent", "worker")
    assert PRIME_AGENT.orchestrator.modes(worker, "session") == ("full-access", None)


def fake_binary(folder: Path, name: str, record: Path) -> None:
    path = folder / name
    path.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{record}"\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_pushes_run_each_harness_command_with_the_owner_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    fake_binary(tmp_path, "agy", tmp_path / "agy.args")
    fake_binary(tmp_path, "prime-agent", tmp_path / "pa.args")
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)
    with pytest.raises(HarnessError):
        asyncio.run(AGY.orchestrator.push(owner("c1"), "done"))
    monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS", "localhost:1")
    asyncio.run(AGY.orchestrator.push(owner("c1"), "task t1 done"))
    asyncio.run(PRIME_AGENT.orchestrator.push(owner("a1"), "task t1 done"))
    assert (tmp_path / "agy.args").read_text().splitlines() == [
        "agentapi",
        "send-message",
        "c1",
        "task t1 done",
    ]
    assert (tmp_path / "pa.args").read_text().splitlines() == ["send", "a1", "task t1 done"]
    with pytest.raises(HarnessError):
        asyncio.run(PRIME_AGENT.orchestrator.push(owner(None), "x"))


def test_permission_follows_the_runtime_mode(tmp_path: Path) -> None:
    read = {"kind": "read", "locations": [{"path": "/etc/hosts"}]}
    inside = {"kind": "edit", "locations": [{"path": str(tmp_path / "a.py")}]}
    outside = {"kind": "edit", "locations": [{"path": "/etc/hosts"}]}
    unknown = {"kind": "edit", "content": [{"type": "mystery"}]}
    command = {"kind": "execute", "rawInput": {"CommandLine": "ls"}}
    assert disposition("approval-required", read, tmp_path) == "allow"
    assert disposition("approval-required", command, tmp_path) == "ask"
    assert disposition("auto-accept-edits", inside, tmp_path) == "allow"
    assert disposition("auto-accept-edits", outside, tmp_path) == "ask"
    assert disposition("auto-accept-edits", unknown, tmp_path) == "ask"
    assert disposition("auto-accept-edits", command, tmp_path) == "ask"
    assert disposition("full-access", command, tmp_path) == "allow"


def test_permission_options_pick_the_kind_asked_for() -> None:
    options = [
        {"optionId": "a1", "kind": "allow_once"},
        {"optionId": "a2", "kind": "allow_always"},
        {"optionId": "d1", "kind": "reject_once"},
    ]
    assert option_for(options, ("allow_always", "allow_once"))["outcome"]["optionId"] == "a2"
    assert option_for(options[:1], ("allow_always", "allow_once"))["outcome"]["optionId"] == "a1"
    assert option_for(options[:2], ("reject_once",)) == {"outcome": {"outcome": "cancelled"}}


def test_form_fields_are_ordered_and_answered_as_values_or_other_text() -> None:
    schema = {
        "properties": {
            "q10": {"type": "string", "title": "Ten?", "oneOf": [{"const": "1", "title": "Yes"}]},
            "q2": {"type": "string", "title": "Two?", "oneOf": [{"const": "1", "title": "A"}]},
            "q2_other": {"type": "string", "title": "Other"},
        }
    }
    fields = form_fields(schema)
    assert [field.key for field in fields] == ["q2", "q10"]
    assert fields[0].other == "q2_other" and fields[1].other is None
    answer = Answer(request_id="r1", choice="A")
    assert form_answer(fields[0], answer) == {"q2": "1"}
    typed = Answer(request_id="r1", text="purple")
    assert form_answer(fields[0], typed) == {"q2_other": "purple"}


def test_error_replies_map_to_failures_with_their_reset_time() -> None:
    assert error_failure(-32000, "Authentication required", NOW) == HarnessFailed(kind="auth")
    limited = error_failure(-32603, "429 RESOURCE_EXHAUSTED. Resets in 4m42s.", NOW)
    assert limited == HarnessFailed(kind="usage_limit", reset_at=NOW + 282.0)
    assert error_failure(-32603, "provider exploded", NOW) is None
    stamp = 'quotaResetTimeStamp: "2026-12-15T07:00:00Z"'
    assert reset_at(stamp, NOW) == 1797318000.0


def test_prime_agent_authentication_errors_fail_as_auth() -> None:
    data = {"details": "403 You do not have access to model 'm'", "category": "authentication"}
    text = f"Internal error {json.dumps(data)}"
    worker = PRIME_AGENT.worker
    assert worker.failure(-32603, text, NOW) == HarnessFailed(kind="auth")
    other = json.dumps({"details": "boom", "category": "other"})
    assert worker.failure(-32603, f"Internal error {other}", NOW) is None


def test_orchestrator_modes_accept_equals_flags() -> None:
    assert AGY.orchestrator.modes(proc("agy", "--mode=accept-edits"), None) == (
        "auto-accept-edits",
        "default",
    )
    assert not PRIME_AGENT.orchestrator.is_me(proc("prime-agent", "--mode=daemon"))


def test_agy_requires_the_advertised_config_option_model_path() -> None:
    from unittest.mock import AsyncMock

    async def run() -> None:
        session = SimpleNamespace(
            spec=SimpleNamespace(target=SimpleNamespace(model="m")),
            started={"models": {"currentModelId": "m", "availableModels": [{"modelId": "m"}]}},
            request=AsyncMock(),
            native_id="s",
        )
        with pytest.raises(HarnessError) as error:
            await AgyWorker().select_model(session)
        assert error.value.kind == "protocol"
        session.request.assert_not_called()
        session.started = {
            "configOptions": [{"id": "model", "currentValue": "other", "options": [{"value": "m"}]}]
        }
        await AgyWorker().select_model(session)
        session.request.assert_awaited_once_with(
            "session/set_config_option", {"sessionId": "s", "configId": "model", "value": "m"}
        )

    asyncio.run(run())


def test_agy_under_full_access_does_not_step_down_from_the_auto_ceiling(tmp_path: Path) -> None:
    from delegate.config import Limits, Target
    from delegate.delegate import DelegateRequest, resolve_modes

    request = DelegateRequest(brief="b", title="t", cwd=tmp_path)
    target = Target(name="a", harness="agy", model="m")
    assert resolve_modes(
        request, target, ("full-access", "default"), Limits(), AGY.worker.capabilities("1.5.31")
    ) == ("auto", "default")


@pytest.mark.parametrize("mode", ["approval-required", "auto-accept-edits", "auto", "full-access"])
def test_agy_inherits_every_runtime_mode_when_the_ceiling_allows_it(
    tmp_path: Path, mode: str
) -> None:
    from delegate.config import Limits, Target
    from delegate.delegate import DelegateRequest, resolve_modes

    request = DelegateRequest(brief="b", title="t", cwd=tmp_path)
    target = Target(name="a", harness="agy", model="m")
    assert resolve_modes(
        request,
        target,
        (mode, "default"),
        Limits(max_permissions="full-access"),
        AGY.worker.capabilities("1.5.31"),
    ) == (mode, "default")
