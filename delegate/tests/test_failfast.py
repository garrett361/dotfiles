import asyncio
import shlex
from pathlib import Path

import psutil
import pytest
from conftest import World

from delegate.cli import build_parser


def snapshot(world: World) -> tuple:
    state_root = Path(world.env["DG_STATE_DIR"])
    output_metrics = state_root / "metrics" / "output"
    roots = (state_root, world.runtime, world.root / "sessions")
    files = tuple(
        (
            str(path),
            path.lstat().st_mode,
            path.readlink() if path.is_symlink() else path.read_bytes() if path.is_file() else None,
        )
        for root in roots
        for path in ([root, *sorted(root.rglob("*"))] if root.exists() else [])
        if path != state_root
        and path != state_root / "metrics"
        and path != output_metrics
        and not path.is_relative_to(output_metrics)
    )
    processes = set()
    for proc in psutil.process_iter():
        try:
            if (
                any(arg.startswith("delegate") for arg in proc.cmdline())
                and proc.environ().get("DG_STATE_DIR") == world.env["DG_STATE_DIR"]
                and proc.status() != psutil.STATUS_ZOMBIE
            ):
                processes.add((proc.pid, proc.create_time()))
        except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError, SystemError):
            continue
    return files, processes


def parses(command: str) -> None:
    assert command
    try:
        build_parser().parse_args(shlex.split(command)[1:])
    except SystemExit as error:
        assert error.code == 0


def local_cli(
    world: World,
    args: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    owner: object | None = None,
) -> tuple[int, dict]:
    import io
    import json
    import sys

    from delegate.cli import main
    from delegate.model import Owner
    from delegate.store import proc_ref

    found = Owner(proc=proc_ref(), harness="fake", parent_thread=None) if owner is None else owner
    monkeypatch.setattr("delegate.cli.find_owner", lambda _: found)
    for name, value in world.env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "stdin", io.StringIO("@say unused"))
    code = main([*args, "--json"])
    return code, json.loads(capsys.readouterr().out)


CLI_GREEN = [
    ("capabilities", "--fields", "bogus"),
    ("delegate", "missing"),
    ("delegate", "--harness", "fake", "--model", "missing"),
    ("delegate", "--harness", "fake", "--model", "script"),
    ("delegate", "--harness", "missing", "--model", "scripted"),
    ("delegate", "fake", "--group", " "),
    ("delegate", "fake", "--group", "x" * 129),
    ("delegate", "fake", "--after", "ffff"),
    ("delegate", "fake", "--after", ""),
    ("delegate", "fake", "--request-id", "../bad"),
    ("delegate", "fake", "--permissions", "bad"),
    ("delegate", "fake", "--max-depth", "0"),
    ("delegate", "fake", "--max-depth", "abc"),
    ("delegate", "fake", "--deadline", "0"),
    ("delegate", "fake", "--deadline", "nan"),
    ("delegate", "fake", "--deadline", "2w"),
    ("delegate", "fake", "--cwd", "/nonexistent-example"),
    ("delegate", "fake", "--skill", "missing"),
    ("delegate", "fake", "--brief-file", "/nonexistent-example"),
    ("delegate", "fake", "--output-schema", "/nonexistent-example"),
    ("send", "ffff", "--delivery", "bad"),
    ("send", "ffff", "--brief-file", "/nonexistent-example"),
    ("send", "ffff", "--output-schema", "/nonexistent-example"),
    *(
        (command, "../bad")
        for command in ("status", "wait", "send", "answer", "approve", "deny", "cancel", "close")
    ),
    *((command, "--group", "missing") for command in ("wait", "cancel", "close", "ls", "usage")),
    ("ls", "--fields", "score"),
    ("ls", "--status", "unknown"),
    ("ls", "--group", "g", "--all", "--fields", "score"),
    ("note", ""),
    ("note", "one\ntwo"),
    ("note", "x" * 201),
    ("note", "step"),
    ("wait", "ffff", "--fields", "score,"),
    ("gc", "--older-than", ""),
    ("gc", "--older-than", "-1d"),
    ("gc", "--older-than", "nan"),
    ("gc", "--scratch", "--older-than", "0s"),
    ("route", "start", "missing"),
    ("route", "bad", "native"),
    ("config", "bad"),
    ("doctor", "missing"),
    ("hook", "missing", "event"),
    ("--config-dir", "/nonexistent-example", "capabilities"),
]


@pytest.mark.parametrize("args", CLI_GREEN)
def test_cli_invalid_input_is_read_only(
    world: World,
    args: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = snapshot(world)
    code, result = local_cli(world, args, monkeypatch, capsys)
    assert code in (2, 5), result
    assert result["error"]["kind"] != "internal"
    assert snapshot(world) == before
    parses(result["error"]["next"])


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
def test_cli_rejects_ignored_inputs(
    world: World,
    args: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = snapshot(world)
    code, result = local_cli(world, args, monkeypatch, capsys)
    assert code in (2, 5), result
    assert result["error"]["kind"] != "internal"
    assert snapshot(world) == before
    parses(result["error"]["next"])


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
    ("wait", {"fields": []}),
    ("usage", {"all": True, "session": True}),
    ("wait", {"timeoutMs": 1}),
    ("delegate_task", {"task": "work", "target": "fake"}),
    ("capabilities", {"fields": ["bogus"]}),
    ("delegate", {"brief": "work", "targets": ["fake", "missing"]}),
    ("delegate", {"brief": "work", "targets": ["fake", "fake"], "request_id": "dup"}),
    ("delegate", {"brief": "work", "targets": ["fake"], "deadline": "bad"}),
    ("cancel", {"task_id": "ffff", "group": "g"}),
    ("close", {}),
    ("ls", {"all": True, "group": "g"}),
    ("delegate", {"brief": "unused"}),
    ("delegate", {"brief": "unused", "targets": ["fake"], "harness": "fake"}),
    ("delegate", {"brief": "unused", "targets": ["fake"], "model": "scripted"}),
    ("delegate", {"brief": "unused", "targets": ["fake"], "deadline": "0.0s"}),
    ("wait", {"timeout": "0.0s"}),
    ("wait", {"timeout": "45.001s"}),
    ("wait", {"fields": [""]}),
    ("wait", {"group": "g", "task_ids": ["ffff"]}),
    ("delegate", {"brief": " "}),
    ("delegate", {"brief": "unused", "targets": ["missing"]}),
    ("delegate", {"brief": "unused", "permissions": "bad"}),
    ("delegate", {"brief": "unused", "max_depth": 0}),
    ("delegate", {"brief": "unused", "request_id": ""}),
    ("delegate", {"brief": "unused", "output_schema": {"type": "bad"}}),
    ("delegate", {"brief": "unused", "cwd": "/nonexistent-example"}),
    ("delegate", {"brief": "unused", "group": " "}),
    ("delegate", {"brief": "unused", "after": ["ffff"]}),
    ("delegate", {"brief": "unused", "skill": ["missing"]}),
    ("status", {"task_id": "../bad"}),
    ("cancel", {"task_id": "../bad"}),
    ("send", {"task_id": "ffff", "message": " "}),
    ("send", {"task_id": "ffff", "message": "unused", "delivery": "bad"}),
    ("wait", {"task_ids": ["ffff"]}),
    ("wait", {"timeout": "-0.001s"}),
    ("answer", {"task_id": "ffff"}),
    ("answer", {"task_id": "ffff", "text": " "}),
]


@pytest.mark.parametrize("tool,args", MCP_INPUTS)
def test_mcp_invalid_input_is_read_only(world: World, tool: str, args: dict) -> None:
    from test_mcp import memory_client, text

    connection = memory_client(world)

    async def scenario() -> None:
        async with connection as client:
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
def test_invalid_config_limits_are_refused(
    world: World, setting: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from delegate.cli import main

    world.configure(setting)
    for name, value in world.env.items():
        monkeypatch.setenv(name, value)
    before = snapshot(world)
    assert main(["config", "check", "--json"]) == 5
    capsys.readouterr()
    assert snapshot(world) == before


@pytest.mark.parametrize("batch", [False, True])
def test_invalid_request_never_discovers_prices(
    world: World, monkeypatch: pytest.MonkeyPatch, batch: bool
) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process

    from delegate.delegate import delegate, delegate_many
    from delegate.targets import DelegateRequest
    from delegate.tasks import Services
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
            pending=(
                Question(
                    request_id=RequestId("q"), turn_id="turn", text="Pick", choices=("red", "blue")
                ),
            ),
        )
    )
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg(command, task.id, *args, input="unused")
    assert result.code in (2, 5)
    assert snapshot(world) == before
    assert args[-1] in result.json["error"]["message"]
    parses(result.json["error"]["next"])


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


def test_mcp_invalid_messages_do_not_change_task(world: World) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process
    from test_mcp import connected, text

    store, _, task = in_process(world, "unused", lambda: 1.0)
    store.save(replace(task, supervisor=replace(task.supervisor, pid=99999999)))

    async def scenario() -> None:
        async with connected(world) as client:
            before = snapshot(world)
            result = await client.call_tool("status", {"task_id": task.id, "messages": "::0"})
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


def test_empty_title_is_refused(world: World) -> None:
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("delegate", "fake", "--title", "", input="unused")
    assert result.code == 2
    assert snapshot(world) == before


@pytest.mark.parametrize(
    "tool,args",
    [
        ("capabilities", {"typo": True}),
        ("delegate", {"brief": "unused", "targets": ["fake"], "cwd": ""}),
        ("delegate", {"brief": "unused", "targets": ["fake"], "title": ""}),
    ],
)
def test_mcp_rejects_ignored_arguments(world: World, tool: str, args: dict) -> None:
    from test_mcp import memory_client, text

    connection = memory_client(world)

    async def scenario() -> None:
        async with connection as client:
            before = snapshot(world)
            result = await client.call_tool(tool, args)
            assert result.is_error, text(result)
            assert snapshot(world) == before

    asyncio.run(scenario())


def test_invalid_fields_do_not_change_task(world: World) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process

    store, _, task = in_process(world, "unused", lambda: 1.0)
    store.save(replace(task, supervisor=replace(task.supervisor, pid=99999999)))
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("ls", "--all", "--fields", "score")
    assert result.code == 2
    assert snapshot(world) == before


def test_invalid_config_encoding_is_refused(world: World) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_bytes(b"\xff")
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("config", "check")
    assert result.json["error"]["kind"] == "config_invalid"
    assert snapshot(world) == before


def test_missing_route_credential_is_refused(world: World) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text().replace('model = "scripted"', 'model = "scripted"\nroute = "keyed"')
        + '\n[routes.keyed]\nkind = "direct"\nupstream = "https://example.com"\n'
        'key_env = "EXAMPLE_ABSENT_CREDENTIAL"\n'
    )
    world.env.pop("EXAMPLE_ABSENT_CREDENTIAL", None)
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("delegate", "fake", input="unused")
    assert result.code in (2, 5), result
    assert "EXAMPLE_ABSENT_CREDENTIAL" in result.json["error"]["message"]
    assert snapshot(world) == before


@pytest.mark.parametrize("command", ["answer", "approve", "deny"])
def test_wrong_reply_type_is_read_only(world: World, command: str) -> None:
    from dataclasses import replace

    from test_failure_paths import in_process

    from delegate.types import Approval, Question, RequestId

    store, _, task = in_process(world, "unused", lambda: 1.0)
    request = (
        Approval(request_id=RequestId("q"), turn_id="turn", action="write", detail="file")
        if command == "answer"
        else Question(
            request_id=RequestId("q"), turn_id="turn", text="Pick", choices=("red", "blue")
        )
    )
    store.save(
        replace(
            task,
            status="waiting",
            supervisor=replace(task.supervisor, pid=99999999),
            pending=(request,),
        )
    )
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg(command, task.id, "--request", "q", input="red")
    assert result.json["error"]["kind"] == (
        "cannot_approve" if command == "answer" else "request_unknown"
    )
    assert snapshot(world) == before


@pytest.mark.parametrize(
    "args,accepted",
    [
        (("delegate", "missing"), ("fake", "rigid")),
        (("delegate", "--harness", "missing", "--model", "scripted"), ("fake",)),
        (("route", "start", "missing"), ("native",)),
    ],
)
def test_unknown_names_list_choices(
    world: World, args: tuple[str, ...], accepted: tuple[str, ...]
) -> None:
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg(*args, input="unused")
    assert result.code in (2, 5)
    assert "missing" in result.json["error"]["message"]
    assert all(value in result.json["error"]["message"] for value in accepted)
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


@pytest.mark.parametrize(
    "tool,args",
    [
        ("delegate", {"brief": "unused", "targets": ["fake"], "harness": "missing"}),
        ("delegate", {"brief": "unused", "targets": ["fake"], "model": "missing"}),
        ("delegate", {"brief": "unused", "targets": ["fake"], "skill": [1]}),
        ("wait", {"all": "bad"}),
        ("wait", {"task_ids": [1]}),
        ("answer", {"task_id": "ffff", "option": 1}),
        ("answer", {"task_id": "ffff", "text": "unused", "request": 1}),
    ],
)
def test_mcp_remaining_invalid_arguments_are_read_only(world: World, tool: str, args: dict) -> None:
    from test_mcp import memory_client, text

    connection = memory_client(world)

    async def scenario() -> None:
        async with connection as client:
            before = snapshot(world)
            result = await client.call_tool(tool, args)
            assert result.is_error, text(result)
            assert snapshot(world) == before
            assert text(result).rsplit("next: ", 1)[1].strip() in {
                tool.name for tool in (await client.list_tools()).tools
            }

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "args",
    [
        ("capabilities", "--json=bad"),
        ("delegate", "fake", "--plan=bad"),
        ("wait", "--all=bad"),
        ("ls", "--all=bad"),
        ("ls", "--pending=bad"),
        ("usage", "--session=bad"),
        ("usage", "--all=bad"),
        ("gc", "--scratch=bad"),
        ("delegate", "--help=bad"),
        ("models", "--search"),
    ],
)
def test_boolean_flags_and_missing_values_are_read_only(
    world: World, args: tuple[str, ...]
) -> None:
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg(*args, input="unused")
    assert result.code == 2, result
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


def test_route_start_missing_credential_is_read_only(world: World) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text() + '\n[routes.keyed]\nkind = "gemini-translator"\n'
        'upstream = "https://example.com"\nkey_env = "EXAMPLE_ABSENT_CREDENTIAL"\n'
    )
    world.env.pop("EXAMPLE_ABSENT_CREDENTIAL", None)
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("route", "start", "keyed")
    assert result.code in (2, 5)
    assert "EXAMPLE_ABSENT_CREDENTIAL" in result.json["error"]["message"]
    assert snapshot(world) == before


@pytest.mark.parametrize("change", ["model", "option"])
def test_invalid_target_configuration_is_read_only(world: World, change: str) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    contents = config.read_text()
    contents = (
        contents.replace('model = "scripted"', 'model = ""')
        if change == "model"
        else contents.replace("options = {", 'options = { unknown = "value",')
    )
    config.write_text(contents)
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("delegate", "fake", input="unused")
    assert result.code in (2, 5), result
    assert ("model" if change == "model" else "unknown") in result.json["error"]["message"]
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


@pytest.mark.parametrize("command", ["delegate", "config"])
@pytest.mark.parametrize("content", [b"{missing}", b"\xff", b"{"])
def test_invalid_prompt_configuration_is_read_only(
    world: World, command: str, content: bytes
) -> None:
    folder = world.root / "prompts"
    (folder / "base").mkdir(parents=True)
    (folder / "base" / "output_schema.md").write_bytes(content)
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(f'prompts_dir = "{folder}"\n' + config.read_text())
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg(command, "fake" if command == "delegate" else "check", input="unused")
    assert result.code == 5, result
    assert result.json["error"]["kind"] == "config_invalid"
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


@pytest.mark.parametrize(
    "args", [("../bad",), ("ffff",), ("ffff", "--ready-fd", "bad"), ("ffff", "--ready-fd", "-1")]
)
def test_invalid_supervisor_arguments_are_read_only(world: World, args: tuple[str, ...]) -> None:
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("supervise", *args)
    assert result.code == 2, result
    assert result.json["error"]["kind"] == "bad_arguments"
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


def test_invalid_route_kind_lists_choices(world: World) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(config.read_text() + '\n[routes.bad]\nkind = "unknown"\n')
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("config", "check")
    assert result.code == 5
    message = result.json["error"]["message"]
    assert all(value in message for value in ("unknown", "direct", "gemini-translator"))
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


def test_send_help_explains_busy_thread_queueing(world: World) -> None:
    ran = world.orchestrator().dg("send", "--help", json_output=False)
    assert ran.code == 0
    assert "after the current task" in ran.stdout
