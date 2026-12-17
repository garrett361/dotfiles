"""Reasoning effort: defaults, CLI/MCP overrides, validation, capabilities and harness mapping."""

import asyncio
import json
import sys
import textwrap
from pathlib import Path

import pytest

from delegate.config import Target, check_config
from delegate.harnesses.acp import AcpSession, effort_option, option_values
from delegate.harnesses.agy import AgyWorker
from delegate.harnesses.base import SessionSpec
from delegate.harnesses.claude import ClaudeWorker
from delegate.harnesses.claude import command as claude_command
from delegate.harnesses.codex import CodexWorker, thread_config
from delegate.harnesses.prime_agent import PrimeAgentWorker
from delegate.routes.base import RouteEnv
from delegate.types import NativeSessionId, TurnEnded
from tests.conftest import World
from tests.test_mcp import META_SESSION, SESSION, call, connected


def test_target_effort_accepts_string_or_integer_and_rejects_bool_or_empty(tmp_path: Path) -> None:
    good = tmp_path / "good.toml"
    good.write_text(
        '[targets.a]\nharness = "fake"\nmodel = "scripted"\neffort = "high"\n'
        '[targets.b]\nharness = "fake"\nmodel = "scripted"\neffort = 4\n'
    )
    config, issues = check_config(good, environ={})
    assert config is not None and not issues
    assert config.targets["a"].effort == "high"
    assert config.targets["b"].effort == 4
    assert type(config.targets["b"].effort) is int

    for bad_val in ("true", '""', '"   "'):
        bad = tmp_path / "bad.toml"
        bad.write_text(f'[targets.t]\nharness = "fake"\nmodel = "scripted"\neffort = {bad_val}\n')
        parsed, found = check_config(bad, environ={})
        assert parsed is None
        assert any(i.kind == "invalid_value" and i.where == "targets.t.effort" for i in found), (
            bad_val,
            found,
        )


@pytest.mark.slow
def test_cli_effort_default_override_refusal_and_passthrough(world: World) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text()
        + '[targets.smart]\nharness = "fake"\nmodel = "scripted"\neffort = "high"\n'
        + 'note = "keep this note"\n'
        + '[targets.numeric]\nharness = "fake"\nmodel = "scripted"\neffort = 2\n'
        + 'options = { efforts = "1,2,3" }\n'
        + '[targets.opaque]\nharness = "fake"\nmodel = "scripted"\n'
        + 'options = { efforts = "none" }\n'
        + '[targets.noeffort]\nharness = "fake"\nmodel = "scripted"\n'
        + 'options = { efforts = "" }\n'
    )
    orchestrator = world.orchestrator()

    caps = orchestrator.dg("capabilities", "--verbose").json["targets"]
    by_name = {target["name"]: target for target in caps}
    assert by_name["smart"]["effort"] == "high"
    assert by_name["smart"]["accepted_efforts"] == ["low", "medium", "high"]
    assert by_name["numeric"]["effort"] == 2
    assert by_name["numeric"]["accepted_efforts"] == [1, 2, 3]
    assert by_name["opaque"]["accepted_efforts"] is None
    assert by_name["noeffort"]["accepted_efforts"] == []

    text_caps = orchestrator.dg("capabilities", "--verbose", json_output=False).stdout
    assert "effort=high" in text_caps
    assert "efforts=low,medium,high" in text_caps

    models = orchestrator.dg("models", "--harness", "fake").json["models"]
    assert all("efforts" not in m for m in models)

    default_id = orchestrator.delegate("@effort", target="smart")
    assert world.settled(default_id).result == '"high"'

    override_id = orchestrator.delegate("@effort", "--effort", "low", target="smart")
    assert world.settled(override_id).result == '"low"'
    override_thread = world.store.thread(world.task(override_id).thread_id)
    assert override_thread.target.note == "keep this note"
    assert override_thread.target.effort == "low"

    num_id = orchestrator.delegate("@effort", "--effort", "3", target="numeric")
    assert world.settled(num_id).result == "3"

    opaque_id = orchestrator.delegate("@effort", "--effort", "custom-tier", target="opaque")
    assert world.settled(opaque_id).result == '"custom-tier"'

    refused = orchestrator.dg("delegate", "smart", "--effort", "turbo", input="@effort")
    assert refused.code != 0
    assert refused.json["error"]["kind"] == "effort_unsupported"
    assert "low, medium, high" in refused.json["error"]["message"]

    refused_empty = orchestrator.dg("delegate", "noeffort", "--effort", "low", input="@effort")
    assert refused_empty.code != 0
    assert refused_empty.json["error"]["kind"] == "effort_unsupported"


@pytest.mark.slow
def test_mcp_capabilities_and_delegate_task_effort(world: World) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text()
        + '[targets.smart]\nharness = "fake"\nmodel = "scripted"\neffort = "high"\n'
        + '[targets.numeric]\nharness = "fake"\nmodel = "scripted"\n'
        + 'options = { efforts = "1,2,3" }\n'
    )

    async def scenario() -> tuple[dict, dict, dict]:
        async with connected(world) as client:
            meta = {META_SESSION: SESSION}
            caps = await call(client, "capabilities", meta, verbose=True)
            overridden = await call(
                client,
                "delegate",
                meta,
                brief="@effort",
                targets=["smart"],
                effort="low",
            )
            numeric = await call(
                client,
                "delegate",
                meta,
                brief="@effort",
                targets=["numeric"],
                effort=2,
            )
            for task in (overridden, numeric):
                await call(client, "wait", meta, task_ids=[task["task_id"]])
            return caps, overridden, numeric

    caps, overridden, numeric = asyncio.run(scenario())
    by_name = {target["name"]: target for target in caps["targets"]}
    assert by_name["smart"]["effort"] == "high"
    assert by_name["smart"]["accepted_efforts"] == ["low", "medium", "high"]
    assert by_name["numeric"]["accepted_efforts"] == [1, 2, 3]
    assert world.settled(overridden["task_id"]).result == '"low"'
    assert world.settled(numeric["task_id"]).result == "2"


def test_claude_worker_advertises_sdk_efforts_and_passes_flag(tmp_path: Path) -> None:
    worker = ClaudeWorker()
    target = Target(name="opus", harness="claude", model="opus", effort="xhigh")
    accepted = worker.effort_values(target, RouteEnv())
    assert accepted is not None
    assert {"low", "medium", "high"}.issubset(set(accepted))
    spec = SessionSpec(
        target=target,
        cwd=tmp_path,
        env={},
        route=RouteEnv(),
        runtime_mode="auto",
        interaction_mode="default",
    )
    argv = claude_command(spec, NativeSessionId("s1"))
    assert "--effort=xhigh" in argv
    plain = SessionSpec(
        target=Target(name="opus", harness="claude", model="opus"),
        cwd=tmp_path,
        env={},
        route=RouteEnv(),
        runtime_mode="auto",
        interaction_mode="default",
    )
    assert not any(
        arg.startswith("--effort") for arg in claude_command(plain, NativeSessionId("s1"))
    )


def test_codex_worker_reads_effort_levels_from_cache_and_maps_target_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = {
        "models": [
            {
                "slug": "gpt-test-a",
                "visibility": "list",
                "supported_reasoning_levels": [{"effort": "low"}, {"effort": "ultra"}],
            },
            {
                "slug": "gpt-test-b",
                "visibility": "list",
                "supported_reasoning_levels": [{"effort": "medium"}, {"effort": "high"}],
            },
        ]
    }
    (tmp_path / "models_cache.json").write_text(json.dumps(cache))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    worker = CodexWorker()
    models = worker.list_models(RouteEnv())
    assert [m.id for m in models] == ["gpt-test-a", "gpt-test-b"]
    a = Target(name="a", harness="codex", model="gpt-test-a", effort="ultra")
    assert worker.effort_values(a, RouteEnv()) == ("low", "ultra")
    assert worker.effort_values(a, RouteEnv(base_url="https://llm.example.com/v1")) is None
    unknown = Target(name="u", harness="codex", model="gpt-missing")
    assert worker.effort_values(unknown, RouteEnv()) is None
    spec = SessionSpec(
        target=a,
        cwd=tmp_path,
        env={},
        route=RouteEnv(),
        runtime_mode="auto",
        interaction_mode="default",
    )
    assert thread_config(spec) == {"model_reasoning_effort": "ultra"}
    legacy = SessionSpec(
        target=Target(name="a", harness="codex", model="gpt-test-a", options={"effort": "high"}),
        cwd=tmp_path,
        env={},
        route=RouteEnv(),
        runtime_mode="auto",
        interaction_mode="default",
    )
    assert thread_config(legacy) == {}


def test_acp_effort_option_handles_categories_ids_and_grouped_options() -> None:
    grouped = {
        "id": "reasoningEffort",
        "type": "select",
        "options": [
            {"group": "Standard", "options": [{"value": "low"}, {"value": "medium"}]},
            {"group": "Deep", "options": [{"value": "high"}, {"value": 4}]},
        ],
    }
    assert effort_option([{"id": "model"}, grouped]) == grouped
    assert option_values(grouped) == ("low", "medium", "high", 4)


def write_fake_acp_agent(path: Path, log: Path) -> None:
    script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json, sys
        log = {str(log)!r}
        model = "model-a"
        levels = {{"model-a": ["low", "high"], "model-b": ["low", "medium", "high", "xhigh"]}}
        def opts(m, cur="low"):
            return [
                {{"id": "model", "type": "select", "currentValue": m,
                  "options": [{{"value": k}} for k in levels]}},
                {{"id": "thought_level", "category": "thought_level", "type": "select",
                  "currentValue": cur, "options": [{{"value": v}} for v in levels[m]]}},
            ]
        for line in sys.stdin:
            msg = json.loads(line)
            with open(log, "a") as f:
                f.write(json.dumps(msg) + "\\n")
            m = msg.get("method")
            mid = msg.get("id")
            if mid is None:
                continue
            if m == "initialize":
                res = {{
                    "protocolVersion": 1,
                    "agentCapabilities": {{}},
                    "agentInfo": {{"name": "fake", "version": "1.5.31"}},
                }}
            elif m == "session/new":
                res = {{
                    "sessionId": "s1",
                    "modes": {{"availableModes": [{{"id": "yolo"}}], "currentModeId": "yolo"}},
                    "configOptions": opts(model),
                }}
            elif m == "session/set_config_option":
                cid = msg["params"]["configId"]
                val = msg["params"]["value"]
                if cid == "model":
                    model = val
                    res = {{"configOptions": opts(model)}}
                else:
                    res = {{"configOptions": opts(model, val)}}
            elif m == "session/prompt":
                res = {{"stopReason": "end_turn"}}
            else:
                res = {{}}
            sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": mid, "result": res}}) + "\\n")
            sys.stdout.flush()
        """
    )
    path.write_text(script)
    path.chmod(0o755)


def test_agy_worker_discovers_per_model_efforts_and_sets_thought_level(tmp_path: Path) -> None:
    agent = tmp_path / "fake-agy"
    log = tmp_path / "log.jsonl"
    write_fake_acp_agent(agent, log)
    worker = AgyWorker(binary=str(agent))
    target_b = Target(name="b", harness="agy", model="model-b", effort="xhigh")
    assert worker.effort_values(target_b, RouteEnv()) == ("low", "medium", "high", "xhigh")
    target_a = Target(name="a", harness="agy", model="model-a")
    assert worker.effort_values(target_a, RouteEnv()) == ("low", "high")

    log.unlink(missing_ok=True)
    spec = SessionSpec(
        target=target_b,
        cwd=tmp_path,
        env={"DG_STATE_DIR": str(tmp_path / "state")},
        route=RouteEnv(),
        runtime_mode="full-access",
        interaction_mode="default",
    )

    async def run_turn() -> None:
        async with worker.open(spec) as session:
            assert isinstance(session, AcpSession)
            await session.prompt("hi", None)
            async for event in session.events():
                if isinstance(event, TurnEnded):
                    break

    asyncio.run(run_turn())
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    sets = [c["params"] for c in calls if c.get("method") == "session/set_config_option"]
    assert sets == [
        {"sessionId": "s1", "configId": "model", "value": "model-b"},
        {"sessionId": "s1", "configId": "thought_level", "value": "xhigh"},
    ]


def write_fake_prime_agent(path: Path, log: Path) -> None:
    script = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import json, sys
        args = sys.argv[1:]
        log = {str(log)!r}
        if args and args[0] == "list":
            print(json.dumps({{"sessions": [{{"id": "a1", "sessionId": "pa1"}}]}}))
            sys.exit(0)
        if args and args[0] in ("stop", "shutdown"):
            with open(log, "a") as f:
                f.write(json.dumps({{"cmd": args}}) + "\\n")
            sys.exit(0)
        model = '["p","m1"]'
        levels = {{'["p","m1"]': ["low", "high"], '["p","m2"]': ["low", "high", "max"]}}
        if "--model" in args:
            wanted = args[args.index("--model") + 1]
            for key in levels:
                if json.loads(key)[1] == wanted:
                    model = key
        def opts(m, cur="low"):
            return [
                {{"id": "model", "type": "select", "currentValue": m,
                  "options": [{{"value": k}} for k in levels]}},
                {{"id": "thought_level", "category": "thought_level", "type": "select",
                  "currentValue": cur, "options": [{{"value": v}} for v in levels[m]]}},
            ]
        for line in sys.stdin:
            msg = json.loads(line)
            with open(log, "a") as f:
                f.write(json.dumps(msg) + "\\n")
            m = msg.get("method")
            mid = msg.get("id")
            if mid is None:
                continue
            if m == "initialize":
                res = {{
                    "protocolVersion": 1,
                    "agentCapabilities": {{}},
                    "agentInfo": {{"name": "pa", "version": "0.10.8"}},
                }}
            elif m == "session/new":
                res = {{"sessionId": "pa1", "configOptions": opts(model)}}
            elif m == "session/set_config_option":
                cid = msg["params"]["configId"]
                val = msg["params"]["value"]
                if cid == "model":
                    model = val
                    res = {{"configOptions": opts(model)}}
                else:
                    res = {{"configOptions": opts(model, val)}}
            elif m == "session/prompt":
                res = {{"stopReason": "end_turn"}}
            else:
                res = {{}}
            sys.stdout.write(json.dumps({{"jsonrpc": "2.0", "id": mid, "result": res}}) + "\\n")
            sys.stdout.flush()
        """
    )
    path.write_text(script)
    path.chmod(0o755)


def test_prime_agent_worker_discovers_efforts_and_sets_thought_level(tmp_path: Path) -> None:
    agent = tmp_path / "fake-pa"
    log = tmp_path / "pa-log.jsonl"
    write_fake_prime_agent(agent, log)
    worker = PrimeAgentWorker(binary=str(agent))
    target = Target(
        name="pa",
        harness="prime-agent",
        model="m2",
        effort="max",
        options={"provider": "p", "session_dir": str(tmp_path / "sessions")},
    )
    assert worker.effort_values(target, RouteEnv()) == ("low", "high", "max")

    log.unlink(missing_ok=True)
    spec = SessionSpec(
        target=target,
        cwd=tmp_path,
        env={"DG_STATE_DIR": str(tmp_path / "state")},
        route=RouteEnv(),
        runtime_mode="full-access",
        interaction_mode="default",
    )

    async def run_turn() -> None:
        async with worker.open(spec) as session:
            await session.prompt("hi", None)
            async for event in session.events():
                if isinstance(event, TurnEnded):
                    break

    asyncio.run(run_turn())
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    sets = [c["params"] for c in calls if c.get("method") == "session/set_config_option"]
    assert sets == [{"sessionId": "pa1", "configId": "thought_level", "value": "max"}]


def test_effort_cache_uses_default_state_dir_when_env_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delegate.harnesses.acp import cache_path, read_effort_cache, write_effort_cache

    monkeypatch.delenv("DG_STATE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    path = cache_path("agy")
    assert path == tmp_path / ".local" / "state" / "delegate" / "agy" / "efforts.json"
    write_effort_cache("agy", "1.0.0", {"gemini-4-neon": ("low", "medium", "high", "xhigh")})
    assert path.is_file()
    assert read_effort_cache("agy", "1.0.0") == {
        "gemini-4-neon": ("low", "medium", "high", "xhigh")
    }


def test_effort_cache_concurrent_writers_merge_without_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from delegate.harnesses.acp import cache_path, read_effort_cache, write_effort_cache

    monkeypatch.setenv("DG_STATE_DIR", str(tmp_path / "state"))
    workers = 8
    barrier = threading.Barrier(workers)
    errors: list[Exception] = []

    def writer(idx: int) -> None:
        try:
            barrier.wait()
            for round_i in range(5):
                write_effort_cache("agy", "1.0.0", {f"m-{idx}-{round_i}": ("low", "high")})
        except (OSError, ValueError) as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    path = cache_path("agy")
    assert path is not None and path.is_file()
    json.loads(path.read_text())
    leftovers = list(path.parent.glob("*.tmp"))
    assert leftovers == []
    loaded = read_effort_cache("agy", "1.0.0")
    expected_keys = {f"m-{i}-{r}" for i in range(workers) for r in range(5)}
    assert set(loaded) == expected_keys


def test_failed_probe_is_memoized_per_process(tmp_path: Path) -> None:
    from delegate.harnesses.base import EffortDiscoveryError

    counter = tmp_path / "count.txt"
    agent = tmp_path / "failing-agy"
    agent.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import sys
            with open({str(counter)!r}, "a") as f:
                f.write("1\\n")
            sys.exit(1)
            """
        )
    )
    agent.chmod(0o755)
    worker = AgyWorker(binary=str(agent))
    target = Target(name="neon", harness="agy", model="gemini-4-neon")
    with pytest.raises(EffortDiscoveryError):
        worker.effort_values(target, RouteEnv())
    with pytest.raises(EffortDiscoveryError):
        worker.effort_values(target, RouteEnv())
    assert len(counter.read_text().splitlines()) == 1


def test_probe_does_not_reuse_stale_options_across_models(tmp_path: Path) -> None:
    agent = tmp_path / "stale-agy"
    agent.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import json, sys
            for line in sys.stdin:
                msg = json.loads(line)
                m, mid = msg.get("method"), msg.get("id")
                if mid is None:
                    continue
                if m == "initialize":
                    res = {
                        "protocolVersion": 1,
                        "agentCapabilities": {},
                        "agentInfo": {"name": "a", "version": "1.0"},
                    }
                elif m == "session/new":
                    res = {
                        "sessionId": "s1",
                        "configOptions": [
                            {"id": "model", "type": "select", "currentValue": "m1",
                             "options": [{"value": "m1"}, {"value": "m2"}]},
                            {"id": "thought_level", "category": "thought_level",
                             "type": "select", "currentValue": "low",
                             "options": [{"value": "low"}, {"value": "high"}]},
                        ],
                    }
                elif m == "session/set_config_option":
                    res = {}
                else:
                    res = {}
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\\n")
                sys.stdout.flush()
            """
        )
    )
    agent.chmod(0o755)
    worker = AgyWorker(binary=str(agent))
    assert worker.catalog() == {"m1": ("low", "high")}


def test_invalid_effort_refuses_fail_fast_with_accepted_in_next_and_no_side_effects(
    tmp_path: Path,
) -> None:
    from delegate.config import Config
    from delegate.delegate import delegate
    from delegate.harnesses.fake import FakeHarness
    from delegate.model import Owner
    from delegate.prompts.render import render_error
    from delegate.routes.native import NativeRoute
    from delegate.store import Store
    from delegate.targets import DelegateRequest
    from delegate.tasks import Services
    from delegate.types import ProcRef, Refusal

    target = Target(
        name="t",
        harness="fake",
        model="m",
        options={"efforts": "low,medium,high"},
    )
    config = Config(targets={"t": target})
    store = Store(tmp_path / "state")
    spawned: list[object] = []

    async def fake_spawn(*args: object, **kwargs: object) -> None:
        spawned.append((args, kwargs))

    services = Services(
        config=config,
        store=store,
        harnesses={"fake": FakeHarness()},
        routes={"native": NativeRoute()},
        spawn=fake_spawn,
        environ={},
        config_dir=tmp_path,
    )
    owner = Owner(
        harness="fake",
        session="s1",
        proc=ProcRef(pid=1, start_key="0", started=0.0, host="local"),
        parent_thread=None,
    )
    req = DelegateRequest(brief="hi", title="hi", cwd=tmp_path, target="t", effort="bogus")
    result = asyncio.run(delegate(req, owner=owner, services=services))
    assert isinstance(result, Refusal)
    assert result.kind == "effort_unsupported"
    rendered = render_error(result, audience_harness=None, prompts_dir=None)
    assert "low, medium, high" in rendered.message
    assert "low, medium, high" in rendered.next
    assert store.tasks().tasks == ()
    assert list((tmp_path / "state" / "tasks").iterdir()) == []
    assert list((tmp_path / "state" / "threads").iterdir()) == []
    assert spawned == []


def test_discovery_failure_refuses_effort_unchecked_without_side_effects(
    tmp_path: Path,
) -> None:
    from delegate.config import Config
    from delegate.delegate import delegate
    from delegate.harnesses.base import EffortDiscoveryError
    from delegate.harnesses.fake import FakeHarness
    from delegate.model import Owner
    from delegate.routes.native import NativeRoute
    from delegate.store import Store
    from delegate.targets import DelegateRequest
    from delegate.tasks import Services
    from delegate.types import Effort, ProcRef, Refusal

    class FailingHarness(FakeHarness):
        def __init__(self) -> None:
            super().__init__()
            self._worker = self.worker

            def fail_efforts(target: Target, route: RouteEnv) -> tuple[Effort, ...] | None:
                raise EffortDiscoveryError("probe timed out")

            self._worker.effort_values = fail_efforts  # type: ignore[method-assign]

    target = Target(name="t", harness="fake", model="m")
    config = Config(targets={"t": target})
    store = Store(tmp_path / "state")
    spawned: list[object] = []

    async def fake_spawn(*args: object, **kwargs: object) -> None:
        spawned.append((args, kwargs))

    services = Services(
        config=config,
        store=store,
        harnesses={"fake": FailingHarness()},
        routes={"native": NativeRoute()},
        spawn=fake_spawn,
        environ={},
        config_dir=tmp_path,
    )
    owner = Owner(
        harness="fake",
        session="s1",
        proc=ProcRef(pid=1, start_key="0", started=0.0, host="local"),
        parent_thread=None,
    )
    req = DelegateRequest(brief="hi", title="hi", cwd=tmp_path, target="t", effort="high")
    result = asyncio.run(delegate(req, owner=owner, services=services))
    assert isinstance(result, Refusal)
    assert result.kind == "effort_unchecked"
    assert "probe timed out" in result.fields["detail"]
    assert store.tasks().tasks == ()
    assert list((tmp_path / "state" / "tasks").iterdir()) == []
    assert list((tmp_path / "state" / "threads").iterdir()) == []
    assert spawned == []


def test_config_check_reports_unaccepted_default_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from delegate.cli import main

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text(
        textwrap.dedent(
            """\
            [targets.t]
            harness = "fake"
            model = "m"
            effort = "bogus"
            [targets.t.options]
            efforts = "low,high"
            """
        )
    )
    env = {
        "DG_FAKE": "1",
        "DG_CONFIG_DIR": str(cfg_dir),
        "DG_STATE_DIR": str(tmp_path / "state"),
    }
    for key, val in env.items():
        monkeypatch.setenv(key, val)
    buf = io.StringIO()
    monkeypatch.setattr("sys.stdout", buf)
    main(["config", "check", "--json"])
    data = json.loads(buf.getvalue())
    assert any(issue["where"] == "targets.t.effort" for issue in data["issues"])


def test_parse_effort_only_parses_decimal_digits_as_int() -> None:
    from delegate.cli import parse_effort

    assert parse_effort("2") == 2
    assert parse_effort("-1") == -1
    assert parse_effort("²") == "²"
    assert parse_effort("-²") == "-²"


def test_config_check_flags_permissions_above_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from delegate.cli import main

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text(
        textwrap.dedent(
            """\
            [targets.t]
            harness = "fake"
            model = "m"
            permissions = "full-access"
            [limits]
            max_permissions = "approval-required"
            """
        )
    )
    monkeypatch.setenv("DG_FAKE", "1")
    monkeypatch.setenv("DG_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("DG_STATE_DIR", str(tmp_path / "state"))
    buf = io.StringIO()
    monkeypatch.setattr("sys.stdout", buf)
    main(["config", "check", "--json"])
    data = json.loads(buf.getvalue())
    assert any(issue["where"] == "targets.t.permissions" for issue in data["issues"])


def test_config_build_reports_other_issues_alongside_blank_effort(tmp_path: Path) -> None:
    from delegate.config import check_config

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text(
        textwrap.dedent(
            """\
            [limits]
            max_running = "bad"
            [targets.t]
            harness = "fake"
            model = "m"
            effort = "   "
            """
        )
    )
    config, issues = check_config(environ={"DG_CONFIG_DIR": str(cfg_dir)})
    assert config is None
    wheres = {issue.where for issue in issues}
    assert "targets.t.effort" in wheres
    assert "limits.max_running" in wheres
