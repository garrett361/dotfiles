import asyncio
import shlex
from pathlib import Path

import psutil
import pytest
from conftest import World

from delegate.cli import build_parser


def snapshot(world: World) -> tuple:
    roots = (Path(world.env["DG_STATE_DIR"]), world.runtime, world.root / "sessions")
    files = tuple(
        (str(path), path.read_bytes() if path.is_file() else None)
        for root in roots
        for path in sorted(root.rglob("*"))
        if not path.is_socket() and not path.is_symlink()
    )
    processes = tuple(
        sorted(
            (proc.pid, proc.create_time())
            for owner in world.orchestrators
            for proc in owner.proc.children(recursive=True)
            if proc.status() != psutil.STATUS_ZOMBIE
        )
    )
    return files, processes


def parses(command: str) -> None:
    assert command
    try:
        build_parser().parse_args(shlex.split(command)[1:])
    except SystemExit as error:
        assert error.code == 0


CLI_GREEN = [
    ("delegate", "missing"),
    ("delegate", "--harness", "missing", "--model", "scripted"),
    ("delegate", "fake", "--group", " "),
    ("delegate", "fake", "--group", "x" * 129),
    ("delegate", "fake", "--after", "ffff"),
    ("delegate", "fake", "--after", ""),
    ("delegate", "fake", "--request-id", "../bad"),
    ("delegate", "fake", "--role", "bad"),
    ("delegate", "fake", "--mode", "bad"),
    ("delegate", "fake", "--max-depth", "0"),
    ("delegate", "fake", "--max-depth", "abc"),
    ("delegate", "fake", "--timeout", "0"),
    ("delegate", "fake", "--timeout", "nan"),
    ("delegate", "fake", "--timeout", "2w"),
    ("delegate", "fake", "--cwd", "/nonexistent-example"),
    ("delegate", "fake", "--skill", "missing"),
    ("delegate", "fake", "--brief-file", "/nonexistent-example"),
    ("delegate", "fake", "--output-schema", "/nonexistent-example"),
    ("send", "ffff", "--mode", "bad"),
    ("send", "ffff", "--brief-file", "/nonexistent-example"),
    *(
        (command, "../bad")
        for command in ("status", "wait", "send", "answer", "approve", "deny", "cancel", "close")
    ),
    *((command, "--group", "missing") for command in ("wait", "cancel", "close", "ls", "usage")),
    ("ls", "--fields", "score"),
    ("gc", "--older-than", ""),
    ("gc", "--older-than", "-1d"),
    ("gc", "--older-than", "nan"),
    ("gc", "--scratch", "--older-than", "0s"),
    ("route", "start", "missing"),
    ("route", "bad", "native"),
    ("config", "bad"),
    ("hook", "missing", "event"),
    ("--config-dir", "/nonexistent-example", "capabilities"),
]


@pytest.mark.parametrize("args", CLI_GREEN)
def test_cli_invalid_input_is_read_only(world: World, args: tuple[str, ...]) -> None:
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg(*args, input="@say unused")
    assert result.code in (2, 5), result
    assert result.json["error"]["kind"] != "internal"
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


CLI_BUGS = [
    ("delegate", "fake", "--request-id", ""),
    ("delegate", "fake", "--harness", "missing"),
    ("delegate", "fake", "--model", "missing"),
    ("models", "--harness", "missing"),
    ("wait", "--timeout", "-1"),
    ("wait", "--timeout", "nan"),
    ("wait", "--timeout", "inf"),
    ("hook", "fake", "event"),
]


@pytest.mark.parametrize("args", CLI_BUGS)
def test_cli_rejects_ignored_inputs(world: World, args: tuple[str, ...]) -> None:
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg(*args, input="@say unused")
    assert result.code in (2, 5), result
    assert result.json["error"]["kind"] != "internal"
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


def test_refusal_does_not_initialize_state(world: World) -> None:
    world.env["DG_STATE_DIR"] = str(world.root / "absent-state")
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("delegate", "missing", input="unused")
    assert result.code == 5
    assert snapshot(world) == before


@pytest.mark.parametrize("flag", ["--brief-file", "--output-schema"])
def test_invalid_file_encoding_is_refused(world: World, flag: str) -> None:
    path = world.root / "invalid-input"
    path.write_bytes(b"\xff")
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("delegate", "fake", flag, str(path), input="unused")
    assert result.json["error"]["kind"] == "bad_arguments"
    assert str(path) in result.json["error"]["message"]
    assert snapshot(world) == before


def test_invalid_messages_do_not_change_task(world: World) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process

    store, _, task = in_process(world, "unused", lambda: 1.0)
    store.save(replace(task, supervisor=replace(task.supervisor, pid=99999999)))
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("status", task.id, "--messages", "::0")
    assert result.code == 2
    assert snapshot(world) == before


MCP_INPUTS = [
    ("delegate_task", {"task": " "}),
    ("delegate_task", {"task": "unused", "target": "missing"}),
    ("delegate_task", {"task": "unused", "role": "bad"}),
    ("delegate_task", {"task": "unused", "mode": "bad"}),
    ("delegate_task", {"task": "unused", "runtimeMode": "bad"}),
    ("delegate_task", {"task": "unused", "interactionMode": "bad"}),
    ("delegate_task", {"task": "unused", "maxDepth": 0}),
    ("delegate_task", {"task": "unused", "timeoutMs": -1}),
    ("delegate_task", {"task": "unused", "taskTimeoutMs": 0}),
    ("delegate_task", {"task": "unused", "clientRequestId": ""}),
    ("delegate_task", {"task": "unused", "outputSchema": {"type": "bad"}}),
    ("delegate_task", {"task": "unused", "cwd": "/nonexistent-example"}),
    ("delegate_task", {"task": "unused", "group": " "}),
    ("delegate_task", {"task": "unused", "after": ["ffff"]}),
    ("delegate_task", {"task": "unused", "skills": ["missing"]}),
    ("task_status", {"taskId": "../bad"}),
    ("task_cancel", {"taskId": "../bad"}),
    ("thread_send", {"taskId": "ffff", "message": " "}),
    ("thread_send", {"taskId": "ffff", "message": "unused", "mode": "bad"}),
    ("wait", {"taskIds": ["ffff"]}),
    ("wait", {"timeoutMs": -1}),
    ("answer", {"taskId": "ffff"}),
    ("answer", {"taskId": "ffff", "text": " "}),
]


@pytest.mark.parametrize("tool,args", MCP_INPUTS)
def test_mcp_invalid_input_is_read_only(world: World, tool: str, args: dict) -> None:
    from test_mcp import connected, text

    async def scenario() -> None:
        async with connected(world) as client:
            before = snapshot(world)
            result = await client.call_tool(tool, args)
            assert result.is_error, text(result)
            assert snapshot(world) == before

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "setting",
    [
        "max_depth = 0",
        "max_running = 0",
        "idle_close_s = -1",
        "result_budget_bytes = -1",
        "max_cost_usd = -1",
        "max_cost_usd = nan",
    ],
)
def test_invalid_config_limits_are_refused(world: World, setting: str) -> None:
    world.configure(setting)
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("config", "check")
    assert result.code == 5, result
    assert snapshot(world) == before


@pytest.mark.xfail(
    strict=True, reason="Validate all requests before route price discovery writes its cache"
)
@pytest.mark.parametrize("batch", [False, True])
def test_invalid_request_never_discovers_prices(
    world: World, monkeypatch: pytest.MonkeyPatch, batch: bool
) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process

    from delegate.delegate import DelegateRequest, Services, delegate, delegate_many
    from delegate.types import Refusal

    store, deps, task = in_process(world, "unused", lambda: 1.0)
    owner = store.thread(task.thread_id).owner
    route = deps.routes["native"]
    seen = []
    monkeypatch.setattr(route, "prices", lambda: seen.append("prices") or {})
    services = Services(
        config=deps.config,
        store=store,
        harnesses=deps.harnesses,
        routes=deps.routes,
        spawn=lambda _: False,
        environ=world.env,
    )
    valid = DelegateRequest(brief="unused", title="unused", cwd=world.root, target="fake")
    invalid = replace(valid, skills=("missing",))
    before = snapshot(world)
    result = asyncio.run(
        delegate_many((valid, invalid), owner=owner, services=services)
        if batch
        else delegate(invalid, owner=owner, services=services)
    )
    assert isinstance(result, Refusal)
    assert seen == []
    assert snapshot(world) == before


@pytest.mark.xfail(
    strict=True, reason="Validate reply arguments before status can mutate a lost task"
)
@pytest.mark.parametrize(
    "command,args",
    [
        ("answer", ("--option", "purple")),
        ("answer", ("--request", "missing")),
        ("approve", ("--request", "missing")),
        ("deny", ("--request", "missing")),
    ],
)
def test_invalid_reply_does_not_change_task(
    world: World, command: str, args: tuple[str, ...]
) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process

    from delegate.types import Question, RequestId

    store, _, task = in_process(world, "unused", lambda: 1.0)
    store.save(
        replace(
            task,
            status="waiting",
            supervisor=replace(task.supervisor, pid=99999999),
            pending=(Question(request_id=RequestId("q"), text="Pick", choices=("red", "blue")),),
        )
    )
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg(command, task.id, *args, input="unused")
    assert result.code in (2, 5)
    assert snapshot(world) == before
    assert args[-1] in result.json["error"]["message"]
    parses(result.json["error"]["next"])


@pytest.mark.xfail(
    strict=True, reason="Validate route names and endpoints while loading configuration"
)
@pytest.mark.parametrize(
    "entry",
    [
        '[routes."../escape"]\nkind = "direct"',
        '[routes.bad]\nkind = "direct"\nupstream = "invalid"',
        '[routes.bad]\nkind = "direct"\nupstream = "https://example.com:invalid"',
        '[routes.native]\nkind = "direct"',
        '[routes.bad]\nkind = "gemini-translator"',
    ],
)
def test_invalid_route_configuration_is_refused(world: World, entry: str) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(path.read_text() + "\n" + entry + "\n")
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("config", "check")
    assert result.code == 5, result
    assert snapshot(world) == before


@pytest.mark.xfail(
    strict=True, reason="Refuse nonfinite and negative local price rates before creating tasks"
)
@pytest.mark.parametrize("price", ["-1", "nan", "inf"])
def test_invalid_price_rates_are_refused(world: World, price: str) -> None:
    path = world.root / "prices.toml"
    path.write_text(f"[scripted]\ninput = {price}\noutput = 1\n")
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text().replace('model = "scripted"', 'model = "scripted"\nroute = "priced"')
        + f'\n[routes.priced]\nkind = "direct"\nprices = "{path}"\n'
    )
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("delegate", "fake", input="unused")
    assert result.code in (2, 5), result
    assert snapshot(world) == before


@pytest.mark.xfail(
    strict=True, reason="Validate MCP message slices before status mutates task records"
)
def test_mcp_invalid_messages_do_not_change_task(world: World) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process
    from test_mcp import connected, text

    store, _, task = in_process(world, "unused", lambda: 1.0)
    store.save(replace(task, supervisor=replace(task.supervisor, pid=99999999)))

    async def scenario() -> None:
        async with connected(world) as client:
            before = snapshot(world)
            result = await client.call_tool("task_status", {"taskId": task.id, "messages": "::0"})
            assert result.is_error, text(result)
            assert snapshot(world) == before

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "flag,content",
    [
        ("--brief-file", " "),
        ("--output-schema", "not-json"),
        ("--output-schema", "[]"),
        ("--output-schema", '{"type":"bad"}'),
    ],
)
def test_invalid_file_contents_are_read_only(world: World, flag: str, content: str) -> None:
    path = world.root / "input"
    path.write_text(content)
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("delegate", "fake", flag, str(path), input="unused")
    assert result.code == 2, result
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


@pytest.mark.xfail(
    strict=True, reason="Reject explicit empty titles instead of replacing them with defaults"
)
def test_empty_title_is_refused(world: World) -> None:
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("delegate", "fake", "--title", "", input="unused")
    assert result.code == 2
    assert snapshot(world) == before


@pytest.mark.xfail(
    strict=True,
    reason="Reject unknown MCP arguments and explicitly empty directory and title values",
)
@pytest.mark.parametrize(
    "tool,args",
    [
        ("capabilities", {"typo": True}),
        ("delegate_task", {"task": "unused", "target": "fake", "cwd": ""}),
        ("delegate_task", {"task": "unused", "target": "fake", "title": ""}),
    ],
)
def test_mcp_rejects_ignored_arguments(world: World, tool: str, args: dict) -> None:
    from test_mcp import connected, text

    async def scenario() -> None:
        async with connected(world) as client:
            before = snapshot(world)
            result = await client.call_tool(tool, args)
            assert result.is_error, text(result)
            assert snapshot(world) == before

    asyncio.run(scenario())
