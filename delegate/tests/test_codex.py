"""The Codex harness: capabilities, the orchestrator role, the protocol drift check and launch."""

import asyncio
import copy
import json
import re
import shutil
import sys
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from delegate.config import Target
from delegate.env import worker_env
from delegate.harnesses import codex_protocol as wire
from delegate.harnesses.base import ProcInfo, SessionSpec
from delegate.harnesses.codex import (
    KEY_ENV,
    PERMISSIONS,
    ROUTE_KEY_ENV,
    CodexHarness,
    CodexSession,
    TurnContext,
    check_protocol,
    launch,
    runtime_mode,
)
from delegate.model import Owner, Thread
from delegate.routes.base import RouteEnv
from delegate.types import (
    RUNTIME_MODES,
    HarnessError,
    HarnessFailed,
    NativeSessionId,
    ProcRef,
    RuntimeMode,
    TaskId,
    ThreadId,
)

KEBAB = {"readOnly": "read-only", "workspaceWrite": "workspace-write"}
KEBAB["dangerFullAccess"] = "danger-full-access"
FAKE_CODEX = """import json, pathlib, shutil, sys
args = sys.argv[1:]
log = pathlib.Path(__file__).with_name("argv.jsonl")
with log.open("a") as out:
    out.write(json.dumps(args) + "\\n")
if args[:2] == ["app-server", "generate-json-schema"]:
    bundle = pathlib.Path(__file__).with_name("bundle.json")
    if not bundle.exists():
        sys.exit(1)
    shutil.copy(bundle, pathlib.Path(args[-1]) / "codex_app_server_protocol.schemas.json")
sys.exit(int(pathlib.Path(__file__).with_name("code").read_text() or 0))
"""

needs_codex = pytest.mark.skipif(shutil.which("codex") is None, reason="codex is not installed")


def fake_codex(folder: Path, code: int = 0) -> tuple[str, ...]:
    """A stand-in codex command that logs its arguments, as T3's fakeCli does."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "codex.py").write_text(FAKE_CODEX)
    (folder / "code").write_text(str(code))
    return (sys.executable, str(folder / "codex.py"))


def calls(folder: Path) -> list[list[str]]:
    log = folder / "argv.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def owner(session: str | None) -> Owner:
    proc = ProcRef(pid=1, start_key="1", host="host", started=0.0, pgid=1)
    return Owner(proc=proc, harness="codex", parent_thread=None, session=session)


def proc(*argv: str, exe: str = "") -> ProcInfo:
    return ProcInfo(pid=1, started=0.0, argv=argv, exe=exe)


def test_capabilities_match_the_probes() -> None:
    harness = CodexHarness()
    worker = harness.worker.capabilities("0.154.0")
    assert (worker.can_ask_questions, worker.can_request_approval, worker.can_resume) == (
        True,
        True,
        True,
    )
    assert (worker.modes, worker.can_plan) == (RUNTIME_MODES, True)
    orchestrator = harness.orchestrator.capabilities("0.154.0")
    assert orchestrator.sandboxed_shell
    assert orchestrator.can_receive_push
    assert not orchestrator.runs_background_commands
    assert orchestrator.shell_timeout_s is None


@pytest.mark.parametrize(
    ("found", "expected"),
    [
        (proc("codex", "-m", "gpt-5.6-luna"), True),
        (proc("/opt/bin/codex", "exec", "hi"), True),
        (proc("node", "cli.js", exe="/opt/codex-latest/bin/codex"), True),
        (proc("codex-code-mode-host"), False),
        (proc("python", "-m", "codex"), False),
        (proc(), False),
    ],
)
def test_is_me_matches_the_codex_executable_only(found: ProcInfo, expected: bool) -> None:
    assert CodexHarness().orchestrator.is_me(found) is expected


def test_the_session_is_named_by_the_codex_thread_id() -> None:
    variable = CodexHarness().orchestrator.session_env
    assert variable is not None
    assert {"CODEX_THREAD_ID": "t-1", "CODEX_SESSION_ID": "s"}.get(variable) == "t-1"


@pytest.mark.parametrize("mode", RUNTIME_MODES)
def test_the_live_mode_inverts_the_turn_settings_dg_sends(mode: RuntimeMode) -> None:
    sent = PERMISSIONS[mode]
    logged = {
        "approval_policy": sent.approval,
        "approvals_reviewer": sent.reviewer,
        "sandbox_policy": {"type": KEBAB[sent.sandbox]},
    }
    assert runtime_mode(wire.parse(TurnContext, logged)) == mode


def thread_log(home: Path, thread_id: str, contexts: list[dict]) -> Path:
    minted = datetime.fromtimestamp((uuid.UUID(thread_id).int >> 80) / 1000)
    folder = home / "sessions" / minted.strftime("%Y/%m/%d")
    folder.mkdir(parents=True)
    path = folder / f"rollout-{minted:%Y-%m-%dT%H-%M-%S}-{thread_id}.jsonl"
    lines = [{"type": "session_meta", "payload": {"id": thread_id}}]
    lines += [{"type": "turn_context", "payload": context} for context in contexts]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def test_modes_come_from_the_latest_turn_context_of_this_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    thread_id = "01a277fd-2f38-74d1-b256-2996656ad1e7"
    earlier = {
        "approval_policy": "never",
        "sandbox_policy": {"type": "danger-full-access"},
        "collaboration_mode": {"mode": "default", "settings": {}},
    }
    latest = {
        "approval_policy": "on-request",
        "approvals_reviewer": "auto_review",
        "sandbox_policy": {"type": "workspace-write", "network_access": False},
        "collaboration_mode": {"mode": "plan", "settings": {"model": "x"}},
        "cwd": "/work",
    }
    thread_log(tmp_path, thread_id, [earlier, latest])
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_THREAD_ID", "unrelated")
    assert CodexHarness().orchestrator.modes(proc("codex"), thread_id) == ("auto", "plan")


def test_modes_are_unknown_without_a_thread_or_its_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    role = CodexHarness().orchestrator
    assert role.modes(proc("codex"), None) == (None, None)
    monkeypatch.setenv("CODEX_THREAD_ID", "01a277fd-2f38-74d1-b256-2996656ad1e7")
    assert role.modes(proc("codex"), "missing") == (None, None)


def test_an_mcp_call_names_its_thread_in_meta() -> None:
    role = CodexHarness().orchestrator
    thread_id = "01a277fd-2f38-74d1-b256-2996656ad1e7"
    turn = {"thread_id": thread_id, "turn_id": "t1", "sandbox_mode": "workspace-write"}
    assert role.meta_session({"threadId": thread_id, "x-codex-turn-metadata": turn}) == thread_id
    assert role.meta_session({"threadId": 7}) is None
    assert role.meta_session({}) is None


def test_push_queues_the_text_on_the_owner_thread(tmp_path: Path) -> None:
    role = CodexHarness(fake_codex(tmp_path)).orchestrator
    asyncio.run(role.push(owner("t-1"), "Delegated task a41c completed"))
    assert calls(tmp_path) == [
        ["queue", "--thread", "t-1", "--message=Delegated task a41c completed"]
    ]


@pytest.mark.parametrize(("session", "code"), [("t-1", 1), (None, 0)])
def test_push_fails_as_protocol_when_codex_cannot_queue(
    tmp_path: Path, session: str | None, code: int
) -> None:
    role = CodexHarness(fake_codex(tmp_path, code)).orchestrator
    with pytest.raises(HarnessError) as raised:
        asyncio.run(role.push(owner(session), "text"))
    assert raised.value.kind == "protocol"


def test_the_stored_surface_covers_every_part_dg_uses() -> None:
    stored = wire.stored()
    assert set(stored["surface"]) == {*wire.METHODS, *(f"item/{kind}" for kind in wire.ITEMS)}
    assert not wire.absent(stored["surface"])
    assert re.fullmatch(r"\d+\.\d+\.\d+", stored["codex_version"])


@pytest.fixture(scope="module")
def bundle() -> dict:
    return wire.generate(["codex"])


@needs_codex
def test_the_stored_surface_is_what_this_codex_generates(bundle: dict) -> None:
    if CodexHarness().version() != wire.stored_version():
        pytest.skip("installed codex is not the stored version")
    assert wire.surface(bundle) == wire.stored()["surface"]


def without_expected_turn(bundle: dict) -> None:
    del bundle["definitions"]["v2"]["TurnSteerParams"]["properties"]["expectedTurnId"]


def with_unused_field(bundle: dict) -> None:
    bundle["definitions"]["v2"]["TurnSteerParams"]["properties"]["note"] = {"type": "string"}


def without_unused_item(bundle: dict) -> None:
    union = bundle["definitions"]["v2"]["ThreadItem"]["oneOf"]
    union[:] = [v for v in union if v["properties"]["type"]["enum"] != ["contextCompaction"]]


def with_new_status(bundle: dict) -> None:
    bundle["definitions"]["v2"]["TurnStatus"]["enum"].append("paused")


@needs_codex
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (without_expected_turn, ("turn/steer",)),
        (with_unused_field, ()),
        (without_unused_item, ()),
        (with_new_status, ("turn/completed", "turn/start", "turn/started")),
    ],
)
def test_drift_is_judged_on_the_parts_dg_reads_and_writes(
    bundle: dict, change: Callable[[dict], None], expected: tuple[str, ...]
) -> None:
    changed = copy.deepcopy(bundle)
    change(changed)
    assert wire.changed(wire.surface(changed), wire.surface(bundle)) == expected


def check(command: tuple[str, ...], user_agent: str) -> HarnessError | None:
    try:
        asyncio.run(check_protocol(user_agent, command))
    except HarnessError as error:
        return error
    return None


@needs_codex
def test_a_new_codex_version_is_checked_against_its_own_schema(
    tmp_path: Path, bundle: dict
) -> None:
    if CodexHarness().version() != wire.stored_version():
        pytest.skip("installed codex is not the stored version")
    same = fake_codex(tmp_path / "same")
    (tmp_path / "same" / "bundle.json").write_text(json.dumps(bundle))
    assert check(same, "dg/9.9.9 (os)") is None
    assert calls(tmp_path / "same")[0][:3] == [
        "app-server",
        "generate-json-schema",
        "--experimental",
    ]
    drifted = fake_codex(tmp_path / "drifted")
    changed = copy.deepcopy(bundle)
    without_expected_turn(changed)
    (tmp_path / "drifted" / "bundle.json").write_text(json.dumps(changed))
    error = check(drifted, "dg/9.9.9 (os)")
    assert error is not None
    assert (error.kind, error.detail) == ("protocol_drift", "turn/steer")


def test_the_stored_version_skips_the_schema_check(tmp_path: Path) -> None:
    broken = fake_codex(tmp_path)
    assert check(broken, f"dg/{wire.stored_version()} (os)") is None
    assert calls(tmp_path) == []
    error = check(broken, "dg/9.9.8 (os)")
    assert error is not None
    assert (error.kind, error.detail) == ("protocol_drift", "generate-json-schema")


def session_spec(route: RouteEnv, tmp_path: Path) -> SessionSpec:
    return SessionSpec(
        target=Target(name="codex", harness="codex", model="m"),
        cwd=tmp_path,
        env={"PATH": "/bin"},
        route=route,
        runtime_mode="auto",
        interaction_mode="default",
    )


def test_the_native_route_starts_a_plain_app_server(tmp_path: Path) -> None:
    argv, env = launch(session_spec(RouteEnv(), tmp_path), ("codex",))
    assert (argv, env) == (["codex", "app-server"], {"PATH": "/bin"})


def test_a_routed_endpoint_becomes_a_provider_whose_key_stays_off_the_command_line(
    tmp_path: Path,
) -> None:
    canary = "canary-value-1234567890"
    route = RouteEnv(base_url="https://llm.example.com/v1", api_key=canary)
    argv, env = launch(session_spec(route, tmp_path), ("codex",))
    assert not any(canary in arg for arg in argv)
    assert env[ROUTE_KEY_ENV] == canary
    assert 'model_providers.dg.base_url="https://llm.example.com/v1"' in argv
    assert f'model_providers.dg.env_key="{ROUTE_KEY_ENV}"' in argv
    assert 'model_provider="dg"' in argv


def test_models_come_from_codex_own_cache_for_its_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = [
        {"slug": "gpt-6-astra", "visibility": "list"},
        {"slug": "gpt-5.6-luna", "visibility": "list"},
        {"slug": "codex-auto-review", "visibility": "hide"},
    ]
    (tmp_path / "models_cache.json").write_text(json.dumps({"models": models}))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    worker = CodexHarness().worker
    assert [model.id for model in worker.list_models(RouteEnv())] == [
        "gpt-6-astra",
        "gpt-5.6-luna",
    ]
    assert worker.list_models(RouteEnv(base_url="https://llm.example.com/v1")) == []


def test_visible_skills_are_codex_and_shared_agent_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for folder in ("codex/skills/review", "home/.agents/skills/report", "codex/skills/notes"):
        (tmp_path / folder).mkdir(parents=True)
    for folder in ("codex/skills/review", "home/.agents/skills/report"):
        (tmp_path / folder / "SKILL.md").write_text("---\nname: x\n---\n")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert CodexHarness().worker.visible_skills() == {"review", "report"}


def test_nested_worker_does_not_inherit_route_key(tmp_path: Path) -> None:
    canary = "synthetic"
    route = RouteEnv(base_url="https://llm.example.com/v1", api_key=canary)
    parent = session_spec(route, tmp_path)
    _, env = launch(parent, ("codex",))
    thread = Thread(
        id=ThreadId("nested"),
        target=parent.target,
        cwd=tmp_path,
        owner=owner("parent"),
        runtime_mode="auto",
        interaction_mode="default",
        depth=1,
        max_depth=2,
        created=0,
    )
    child = worker_env(CodexHarness().worker, RouteEnv(), thread, TaskId("task"), env)
    assert ROUTE_KEY_ENV not in child


def native_thread(tmp_path: Path) -> Thread:
    target = Target(name="codex", harness="codex", model="m")
    return Thread(
        id=ThreadId("native"),
        target=target,
        cwd=tmp_path,
        owner=owner("parent"),
        runtime_mode="auto",
        interaction_mode="default",
        depth=1,
        max_depth=2,
        created=0,
    )


def test_a_native_worker_does_not_inherit_the_orchestrators_openai_key(tmp_path: Path) -> None:
    canary = "synthetic"
    shell = {"PATH": "/bin", "HOME": "/home/x", KEY_ENV: canary}
    env = worker_env(
        CodexHarness().worker, RouteEnv(), native_thread(tmp_path), TaskId("task"), shell
    )
    assert KEY_ENV not in env
    _, launched = launch(session_spec(RouteEnv(), tmp_path), ("codex",))
    assert KEY_ENV not in launched


def test_a_route_key_env_opts_a_native_codex_worker_into_a_key(tmp_path: Path) -> None:
    canary = "synthetic"
    _, env = launch(session_spec(RouteEnv(api_key=canary), tmp_path), ("codex",))
    assert env[KEY_ENV] == canary


@needs_codex
@pytest.mark.parametrize(
    ("record", "method"),
    [
        ("TurnStartParams", "turn/start"),
        ("CommandExecutionRequestApprovalResponse", "item/commandExecution/requestApproval"),
    ],
)
def test_new_required_outbound_fields_are_protocol_drift(
    bundle: dict, record: str, method: str
) -> None:
    changed = copy.deepcopy(bundle)
    definitions = changed["definitions"]
    node = definitions.get(record) or definitions["v2"][record]
    node["properties"]["newRequired"] = {"type": "string"}
    node.setdefault("required", []).append("newRequired")
    assert method in wire.changed(wire.surface(changed), wire.surface(bundle))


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


@pytest.mark.parametrize("rejected", [False, True])
def test_interrupt_cleans_thread_terminals(tmp_path: Path, rejected: bool) -> None:
    from delegate.harnesses.codex import RpcError

    async def check() -> None:
        session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
        session.native_id = NativeSessionId("thread")
        session.turn = "turn"
        session.request = AsyncMock(side_effect=[RpcError({}) if rejected else None, None])
        await session.interrupt()
        assert [call.args[0] for call in session.request.call_args_list] == [
            "turn/interrupt",
            "thread/backgroundTerminals/clean",
        ]
        assert session.request.call_args_list[-1].args[1].threadId == "thread"

    asyncio.run(check())


def test_close_cleans_terminals_before_ending_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import codex

    cleaned = []

    async def clean(self: CodexSession) -> None:
        cleaned.append("clean")

    async def end(process: object) -> None:
        cleaned.append("end")

    monkeypatch.setattr(codex, "spawn", AsyncMock(return_value=Mock()))
    monkeypatch.setattr(codex, "end", end)
    monkeypatch.setattr(CodexSession, "start", AsyncMock())
    monkeypatch.setattr(CodexSession, "read", AsyncMock())
    monkeypatch.setattr(CodexSession, "clean_terminals", clean)

    async def check() -> None:
        async with codex.open_session(session_spec(RouteEnv(), tmp_path)):
            pass

    asyncio.run(check())
    assert cleaned == ["clean", "end"]


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"x": {"type": "string"}}},
        {"type": "object", "properties": {"x": {"type": "string"}}, "additionalProperties": False},
        {
            "type": "object",
            "properties": {"x": {"type": "object", "properties": {}}},
            "required": ["x"],
            "additionalProperties": False,
        },
    ],
)
def test_non_strict_schema_uses_prompt_validation(tmp_path: Path, schema: dict) -> None:
    from delegate.harnesses import codex_protocol as wire

    async def check() -> None:
        session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
        session.native_id = NativeSessionId("thread")
        session.must = AsyncMock(
            return_value=wire.TurnResult(turn=wire.Turn(id="turn", status="inProgress"))
        )
        await session.prompt("answer", schema)
        assert session.must.call_args.args[1].outputSchema is None
        await session.prompt("next", None)
        assert session.must.call_args.args[1].outputSchema is None

    asyncio.run(check())


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ({"responseTooManyFailedAttempts": {"httpStatusCode": 429}}, True),
        ({"httpConnectionFailed": {"httpStatusCode": 429}}, False),
        ("rateLimitExceeded", True),
    ],
)
def test_usage_limit_classification_matches_error_variant(code: object, expected: bool) -> None:
    from delegate.harnesses import codex_protocol as wire
    from delegate.harnesses.codex import is_usage_limit

    assert is_usage_limit(wire.TurnError(message="error", codexErrorInfo=code)) is expected


def test_unknown_exhausted_reset_is_not_replaced_by_known_window() -> None:
    from delegate.harnesses import codex_protocol as wire
    from delegate.harnesses.codex import reset_time

    limits = wire.RateLimits(
        primary=wire.RateLimitWindow(usedPercent=100),
        secondary=wire.RateLimitWindow(usedPercent=100, resetsAt=123),
    )
    assert reset_time(limits) is None


def test_model_specific_limits_do_not_replace_account_limits(tmp_path: Path) -> None:
    session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
    session.rate_limits(
        {"rateLimits": {"limitId": "codex", "primary": {"usedPercent": 10, "resetsAt": 100}}}
    )
    session.rate_limits(
        {"rateLimits": {"limitId": "model", "primary": {"usedPercent": 100, "resetsAt": 200}}}
    )
    assert session.limits is not None
    assert session.limits.primary is not None
    assert session.limits.primary.usedPercent == 10


@pytest.mark.parametrize("turn", [None, "new"])
def test_steering_requires_the_expected_turn(tmp_path: Path, turn: str | None) -> None:
    session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
    session.turn = turn
    session.native_id = NativeSessionId("thread")
    with pytest.raises(HarnessError) as raised:
        asyncio.run(session.steering.steer_turn("old", "next"))
    assert raised.value.kind == "steer_rejected"


@pytest.mark.parametrize(
    ("policy", "reviewer", "expected"),
    [("never", "user", "auto-accept-edits"), ("on-request", "guardian_subagent", "auto")],
)
def test_legacy_runtime_settings_preserve_permission_ceiling(
    policy: str, reviewer: str, expected: str
) -> None:
    from delegate.harnesses.codex import SandboxSetting, TurnContext, runtime_mode

    context = TurnContext(
        approval_policy=policy,
        approvals_reviewer=reviewer,
        sandbox_policy=SandboxSetting(type="workspace-write"),
    )
    assert runtime_mode(context) == expected


def test_push_cancellation_reaps_the_queue_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    from delegate.harnesses import codex

    process = Mock(returncode=None)
    process.wait = AsyncMock(side_effect=[asyncio.CancelledError(), 0])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(codex.CodexOrchestrator().push(owner("thread"), "-message"))
    process.kill.assert_called_once()
    assert process.wait.await_count == 2


def test_record_open_failure_does_not_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import codex

    spawn = AsyncMock()
    monkeypatch.setattr(codex, "spawn", spawn)
    monkeypatch.setattr(codex, "recorder", Mock(side_effect=OSError("record")))

    async def check() -> None:
        async with codex.open_session(session_spec(RouteEnv(), tmp_path)):
            pass

    with pytest.raises(OSError):
        asyncio.run(check())
    spawn.assert_not_awaited()


def test_caller_timeout_is_not_an_open_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses import codex

    monkeypatch.setattr(codex, "spawn", AsyncMock(return_value=Mock()))
    monkeypatch.setattr(codex, "end", AsyncMock())
    monkeypatch.setattr(CodexSession, "start", AsyncMock())
    monkeypatch.setattr(CodexSession, "read", AsyncMock())
    monkeypatch.setattr(CodexSession, "clean_terminals", AsyncMock())

    async def check() -> None:
        async with codex.open_session(session_spec(RouteEnv(), tmp_path)):
            raise TimeoutError("caller")

    with pytest.raises(TimeoutError, match="caller"):
        asyncio.run(check())


def test_completed_turn_discards_unanswered_questions(tmp_path: Path) -> None:
    from delegate.harnesses import codex_protocol as wire

    session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
    session.native_id = NativeSessionId("thread")
    session.questions(
        1,
        wire.parse(
            wire.UserInputParams,
            {
                "threadId": "thread",
                "turnId": "old",
                "itemId": "item",
                "questions": [{"id": "q", "header": "h", "question": "q"}],
            },
        ),
    )
    session.turn_completed({"threadId": "thread", "turn": {"id": "old", "status": "completed"}})
    assert not session.turns


def test_old_completion_keeps_next_turn_file_approval_details(tmp_path: Path) -> None:
    from delegate.types import Approval

    async def check() -> None:
        session = CodexSession(Mock(), session_spec(RouteEnv(), tmp_path))
        session.native_id = NativeSessionId("thread")
        session.item_started(
            {
                "threadId": "thread",
                "turnId": "new",
                "item": {"type": "fileChange", "id": "file", "changes": [{"path": "next.txt"}]},
            }
        )
        session.turn_completed({"threadId": "thread", "turn": {"id": "old", "status": "completed"}})
        await session.serve(
            2,
            "item/fileChange/requestApproval",
            {"threadId": "thread", "turnId": "new", "itemId": "file"},
        )
        session.queue.get_nowait()
        approval = session.queue.get_nowait()
        assert isinstance(approval, Approval)
        assert approval.detail == "next.txt"

    asyncio.run(check())


def test_fixture_scrubber_removes_account_plan() -> None:
    from test_codex_replay import scrub

    assert scrub({"planType": "example-plan"}) == {"planType": None}


def test_reader_handles_record_failure_at_eof(tmp_path: Path) -> None:
    async def check() -> None:
        process = Mock()
        process.stdout.readline = AsyncMock(return_value=b"")
        process.wait = AsyncMock(return_value=0)
        tee = Mock()
        tee.write.side_effect = OSError("record")
        session = CodexSession(process, session_spec(RouteEnv(), tmp_path), tee)
        await session.read()
        assert await session.queue.get() == HarnessFailed(kind="protocol")
        assert session.closed == HarnessFailed(kind="protocol")

    asyncio.run(check())
