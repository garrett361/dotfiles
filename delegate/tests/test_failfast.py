import asyncio
import shlex
from pathlib import Path

import psutil
import pytest
from conftest import World
from support import in_process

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
    ("start", "missing"),
    ("start", "fake", "--group", " "),
    ("start", "fake", "--group", "x" * 129),
    ("start", "fake", "--request-id", "../bad"),
    ("start", "fake", "--permissions", "bad"),
    ("start", "fake", "--max-depth", "0"),
    ("start", "fake", "--max-depth", "abc"),
    ("start", "fake", "--deadline", "0"),
    ("start", "fake", "--deadline", "nan"),
    ("start", "fake", "--deadline", "2w"),
    ("start", "fake", "--cwd", "/nonexistent-example"),
    ("start", "fake", "--brief-file", "/nonexistent-example"),
    ("start", "fake", "--output-schema", "/nonexistent-example"),
    ("queue", "ffff", "--delivery", "bad"),
    ("steer", "ffff", "--output-schema", "missing"),
    ("queue", "ffff", "--brief-file", "/nonexistent-example"),
    ("queue", "ffff", "--output-schema", "/nonexistent-example"),
    *(
        (command, "../bad")
        for command in ("status", "wait", "queue", "answer", "approve", "deny", "cancel", "close")
    ),
    *((command, "--group", "missing") for command in ("wait", "cancel", "close", "ls", "usage")),
    ("close", "abcd", "--group", "g"),
    ("ls", "--fields", "score"),
    ("ls", "--status", "unknown"),
    ("ls", "--group", "g"),
    ("wait", "ffff", "--fields", "score,"),
    ("gc", "threads", "--older-than", ""),
    ("gc", "threads", "--older-than", "-1d"),
    ("gc", "threads", "--older-than", "nan"),
    ("gc", "scratch", "--older-than", "0s"),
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
    ("start", "fake", "--request-id", ""),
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
    result = owner.dg("start", "missing", input="unused")
    assert result.code == 5
    assert snapshot(world) == before


@pytest.mark.parametrize("flag", ["--brief-file", "--output-schema"])
def test_invalid_file_encoding_is_refused(world: World, flag: str) -> None:
    path = world.root / "invalid-input"
    path.write_bytes(b"\xff")
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("start", "fake", flag, str(path), input="unused")
    assert result.json["error"]["kind"] == "bad_arguments"
    assert str(path) in result.json["error"]["message"]
    assert snapshot(world) == before


def test_invalid_messages_do_not_change_task(world: World) -> None:
    from dataclasses import replace

    store, _, task = in_process(world, "unused", lambda: 1.0)
    store.save(replace(task, supervisor=replace(task.supervisor, pid=99999999)))
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("messages", task.id, "::0")
    assert result.code == 2
    assert snapshot(world) == before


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
    assert main(["doctor", "--json"]) == 5
    capsys.readouterr()
    assert snapshot(world) == before


@pytest.mark.parametrize("batch", [False, True])
def test_invalid_request_never_discovers_prices(
    world: World, monkeypatch: pytest.MonkeyPatch, batch: bool
) -> None:
    from dataclasses import replace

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
    invalid = replace(valid, title="")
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
    result = owner.dg(command, task.thread_id, *args, input="unused")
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
        '[routes.bad]\nkind = "proxy"',
    ],
)
def test_invalid_route_configuration_is_refused(world: World, entry: str) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(path.read_text() + "\n" + entry + "\n")
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("doctor")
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
    result = owner.dg("start", "fake", input="unused")
    assert result.code in (2, 5), result
    assert snapshot(world) == before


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
    result = owner.dg("start", "fake", flag, str(path), input="unused")
    assert result.code == 2, result
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


def test_empty_title_is_refused(world: World) -> None:
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("start", "fake", "--title", "", input="unused")
    assert result.code == 2
    assert snapshot(world) == before


def test_invalid_fields_do_not_change_task(world: World) -> None:
    from dataclasses import replace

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
    result = owner.dg("doctor")
    assert result.json["error"]["kind"] == "config_invalid"
    assert snapshot(world) == before


@pytest.mark.parametrize("kind", ["direct", "proxy"])
def test_missing_route_credential_is_refused(world: World, kind: str) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(
        config.read_text().replace('model = "scripted"', 'model = "scripted"\nroute = "keyed"')
        + f'\n[routes.keyed]\nkind = "{kind}"\nupstream = "https://example.com"\n'
        'key_env = "EXAMPLE_ABSENT_CREDENTIAL"\n'
    )
    world.env.pop("EXAMPLE_ABSENT_CREDENTIAL", None)
    owner = world.orchestrator()
    before = snapshot(world)
    result = owner.dg("start", "fake", input="unused")
    assert result.code in (2, 5), result
    assert "EXAMPLE_ABSENT_CREDENTIAL" in result.json["error"]["message"]
    assert snapshot(world) == before


@pytest.mark.parametrize("command", ["answer", "approve", "deny"])
def test_wrong_reply_type_is_read_only(world: World, command: str) -> None:
    from dataclasses import replace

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
    result = owner.dg(command, task.thread_id, "--request", "q", input="red")
    assert result.json["error"]["kind"] == (
        "cannot_approve" if command == "answer" else "request_unknown"
    )
    assert snapshot(world) == before


@pytest.mark.parametrize(
    "args,accepted",
    [
        (("start", "missing"), ("fake", "rigid")),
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
    "args",
    [
        ("capabilities", "--json=bad"),
        ("wait", "--all=bad"),
        ("ls", "--all=bad"),
        ("ls", "--pending=bad"),
        ("usage", "--session=bad"),
        ("usage", "--all=bad"),
        ("gc", "scratch", "--apply=bad"),
        ("start", "--help=bad"),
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
    result = owner.dg("start", "fake", input="unused")
    assert result.code in (2, 5), result
    assert ("model" if change == "model" else "unknown") in result.json["error"]["message"]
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
    result = owner.dg("doctor")
    assert result.code == 5
    message = result.json["error"]["message"]
    assert all(value in message for value in ("unknown", "direct", "proxy"))
    assert snapshot(world) == before
    parses(result.json["error"]["next"])


def test_send_help_explains_busy_thread_queueing(world: World) -> None:
    ran = world.orchestrator().dg("queue", "--help", json_output=False)
    assert ran.code == 0
    assert "after the current task" in ran.stdout


WORKER_COMMANDS = ("queue", "steer", "answer", "approve", "deny", "close", "watch")
TASK_COMMANDS = ("status", "messages", "cancel", "wait")


@pytest.mark.parametrize("command", (*WORKER_COMMANDS, *TASK_COMMANDS))
def test_wrong_id_kind(
    world: World, command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    task = command in TASK_COMMANDS
    before = snapshot(world)
    code, result = local_cli(world, (command, "abcd" if task else "abcd.1"), monkeypatch, capsys)
    assert code == 2
    assert ("TASK_ID" if task else "WORKER_ID") in str(result["error"])
    assert result["error"]["next"] == (f"dg {command} abcd.1" if task else f"dg {command} abcd")
    assert snapshot(world) == before


def test_target_prefix_and_short_paths(world: World) -> None:
    from delegate.control import private_socket

    target = "model-2.test&/" + "x" * 120
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(config.read_text().replace("targets.fake", f'targets."{target}"'))
    owner = world.orchestrator()
    task = owner.delegate("@gate", target=target)
    world.started(task)
    assert task == f"{target}.a.1"
    store = world.store
    worker = store.task(task).thread_id
    assert store.task_dir(task).name == "a.1"
    assert private_socket(store.root, worker, world.env).name.endswith("-a-pa.sock")
    before = store.task(task)
    for command, wrong, right in (
        ("close", "a", worker),
        ("close", "fake.a", worker),
        ("cancel", "fake.a.1", task),
        ("cancel", "a.1", task),
    ):
        ran = owner.dg(command, wrong)
        assert ran.code == 2
        assert shlex.split(ran.json["error"]["next"]) == ["dg", command, right]
        assert ran.json["error"]["kind"] == "target_mismatch"
        assert wrong in ran.json["error"]["message"] and right in ran.json["error"]["message"]
    assert store.task(task) == before
    assert owner.dg("queue", worker, input="more").json["task_id"] == f"{worker}.2"


@pytest.mark.parametrize("name", ["", "-bad", "two words", r"line\nbreak", r"tab\there", r"\u007f"])
def test_invalid_target_name_is_read_only(world: World, name: str) -> None:
    config = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    config.write_text(config.read_text().replace("targets.fake", f'targets."{name}"'))
    owner = world.orchestrator()
    before = snapshot(world)
    ran = owner.dg("start", "rigid", input="unused")
    assert ran.json["error"]["kind"] == "config_invalid"
    assert "printable" in ran.json["error"]["message"]
    assert snapshot(world) == before
