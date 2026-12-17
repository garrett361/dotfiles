import json
import sys
from pathlib import Path

import pytest
from conftest import World

from delegate.harnesses.claude import parse_auth_status
from delegate.harnesses.codex import parse_login_status

CLAUDE_LOGGED_IN = """{
  "loggedIn": true,
  "authMethod": "api_key",
  "apiProvider": "firstParty",
  "analyticsDisabled": false,
  "projectsDirectory": "/home/you/.claude/projects",
  "configDirectory": "/home/you/.claude",
  "loginExpiresAt": null,
  "consoleProfileSignInOffered": true,
  "apiKeySource": "ANTHROPIC_API_KEY"
}"""

CLAUDE_LOGGED_OUT = """{
  "loggedIn": false,
  "authMethod": "none",
  "apiProvider": "firstParty",
  "analyticsDisabled": false,
  "projectsDirectory": "/home/you/.claude/projects",
  "configDirectory": "/home/you/.claude",
  "loginExpiresAt": null,
  "consoleProfileSignInOffered": true
}"""

CODEX_LOGGED_IN = "Logged in using ChatGPT\n"
CODEX_LOGGED_OUT = "Not logged in\n"

PASSED = "doctor-canary-passed"
DROPPED = "doctor-canary-dropped"
ROUTE_KEY = "doctor-canary-route"
OPENAI_KEY = "doctor-canary-openai"


def test_claude_auth_status_parses_the_recorded_output() -> None:
    assert parse_auth_status(CLAUDE_LOGGED_IN) == "logged_in"
    assert parse_auth_status(CLAUDE_LOGGED_OUT) == "logged_out"
    assert parse_auth_status("") == "unknown"


def test_codex_login_status_parses_the_recorded_output() -> None:
    assert parse_login_status(CODEX_LOGGED_IN) == "logged_in"
    assert parse_login_status(CODEX_LOGGED_OUT) == "logged_out"
    assert parse_login_status("") == "unknown"


def test_a_route_login_follows_its_key_variable() -> None:
    from delegate.harnesses.agy import AgyWorker
    from delegate.harnesses.prime_agent import PrimeAgentWorker
    from delegate.routes.base import RouteEnv

    for worker in (AgyWorker(), PrimeAgentWorker()):
        assert worker.login_status(RouteEnv(), {}, None) == "unknown"
        assert worker.login_status(RouteEnv(), {"EXAMPLE_KEY": "set"}, "EXAMPLE_KEY") == "logged_in"
        assert worker.login_status(RouteEnv(), {}, "EXAMPLE_KEY") == "logged_out"


def add_config(world: World, text: str) -> None:
    path = Path(world.env["DG_CONFIG_DIR"]) / "config.toml"
    path.write_text(path.read_text() + "\n" + text)


def write_claude(path: Path, status: str) -> None:
    path.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('9.9.9 (Claude Code)')\n"
        "elif sys.argv[1:3] == ['auth', 'status']:\n"
        f"    sys.stdout.write({status!r})\n"
        "    raise SystemExit(1)\n"
        "raise SystemExit(2)\n"
    )
    path.chmod(0o755)


def write_codex(path: Path, status: str, sandbox_error: str | None = None) -> None:
    sandbox_block = (
        f"    sys.stderr.write({sandbox_error!r})\n    raise SystemExit(1)\n"
        if sandbox_error is not None
        else "    raise SystemExit(0)\n"
    )
    path.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('9.9.9')\n"
        "elif sys.argv[1:3] == ['login', 'status']:\n"
        f"    sys.stderr.write({status!r})\n"
        "    raise SystemExit(0)\n"
        "elif sys.argv[1:4] == ['sandbox', '--', 'true']:\n"
        f"{sandbox_block}"
        "raise SystemExit(2)\n"
    )
    path.chmod(0o755)


def write_codex_recording_env(path: Path, seen: Path) -> None:
    path.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "import os\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('9.9.9')\n"
        "elif sys.argv[1:3] == ['login', 'status']:\n"
        f"    open({str(seen)!r}, 'w').write(json.dumps(dict(os.environ)))\n"
        "    sys.stderr.write('Logged in using ChatGPT\\n')\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(2)\n"
    )
    path.chmod(0o755)


def test_doctor_reports_every_target_without_printing_values(world: World) -> None:
    sessions = world.root / "sessions"
    bindir = world.root / "bin"
    bindir.mkdir()
    write_claude(bindir / "claude", CLAUDE_LOGGED_OUT)
    world.env["PATH"] = f"{bindir}:/usr/bin:/bin"
    world.env["DG_FAKE"] = "claude,codex"
    world.env["DG_FAKE_API_KEY"] = PASSED
    world.env["DG_FAKE_UNPASSED_KEY"] = DROPPED
    world.env["EXAMPLE_API_KEY"] = ROUTE_KEY
    world.env["OPENAI_API_KEY"] = OPENAI_KEY
    add_config(
        world,
        '[targets.out]\nharness = "claude"\nmodel = "sonnet"\n'
        '[targets.nobin]\nharness = "codex"\nroute = "dr"\nmodel = "gpt"\n'
        '[targets.down]\nharness = "fake"\nroute = "gt"\nmodel = "scripted"\n'
        f'options = {{ sessions = "{sessions}" }}\n'
        '[targets.unset]\nharness = "fake"\nmodel = "$DG_MISSING_MODEL"\n'
        f'options = {{ sessions = "{sessions}" }}\n'
        '[routes.gt]\nkind = "gemini-translator"\nupstream = "http://127.0.0.1:9"\n'
        'key_env = "EXAMPLE_API_KEY"\nmodels = { "gemini-x" = "upstream-x" }\n'
        '[routes.dr]\nkind = "direct"\nupstream = "https://example.com/v1"\n'
        'key_env = "OPENAI_API_KEY"\n',
    )
    orchestrator = world.orchestrator()
    ran = orchestrator.dg("doctor", "--verbose")
    assert ran.code == 1, ran
    result = ran.json
    assert result["ok"] is False
    targets = {target["name"]: target for target in result["targets"]}
    assert targets["fake"]["status"] == "ready"
    assert targets["nobin"]["status"] == "binary"
    assert targets["nobin"]["binary"]["path"] is None
    nobin_credentials = {row["name"]: row for row in targets["nobin"]["credentials"]}
    assert nobin_credentials["OPENAI_API_KEY"] == {
        "name": "OPENAI_API_KEY",
        "passed": True,
        "via": "route",
    }
    assert targets["out"]["status"] == "login"
    assert targets["out"]["login"] == "logged_out"
    assert targets["down"]["status"] == "route"
    assert targets["down"]["next"] == "dg route start gt"
    assert targets["unset"]["status"] == "config"
    assert "DG_MISSING_MODEL" in json.dumps(targets["unset"]["config"])
    credentials = {row["name"]: row for row in targets["fake"]["credentials"]}
    assert credentials["DG_FAKE_API_KEY"] == {
        "name": "DG_FAKE_API_KEY",
        "passed": True,
        "via": "credential_env",
    }
    assert credentials["DG_FAKE_UNPASSED_KEY"] == {
        "name": "DG_FAKE_UNPASSED_KEY",
        "passed": False,
        "via": None,
    }
    text = orchestrator.dg("doctor", "--verbose", json_output=False)
    combined = ran.stdout + ran.stderr + text.stdout + text.stderr
    assert PASSED not in combined
    assert DROPPED not in combined
    assert ROUTE_KEY not in combined
    assert OPENAI_KEY not in combined
    assert "DG_FAKE_API_KEY" in combined
    assert "DG_MISSING_MODEL" in combined


@pytest.mark.parametrize(
    ("status", "expected"),
    [(CODEX_LOGGED_IN, "logged_in"), (CODEX_LOGGED_OUT, "logged_out")],
    ids=["logged_in", "logged_out"],
)
def test_doctor_reads_codex_login_status_from_stderr(
    world: World, status: str, expected: str
) -> None:
    bindir = world.root / "bin"
    bindir.mkdir()
    write_codex(bindir / "codex", status)
    world.env["PATH"] = f"{bindir}:/usr/bin:/bin"
    world.env["DG_FAKE"] = "codex"
    add_config(world, '[targets.astra]\nharness = "codex"\nmodel = "gpt"\n')
    orchestrator = world.orchestrator()
    ran = orchestrator.dg("doctor", "--verbose")
    assert ran.code == (1 if expected == "logged_out" else 0), ran
    targets = {target["name"]: target for target in ran.json["targets"]}
    assert targets["astra"]["login"] == expected


def test_doctor_reports_target_option_variables_as_passed(world: World) -> None:
    from delegate.harnesses.prime_agent import NAME as PRIME_AGENT
    from delegate.harnesses.prime_agent import PRIME_KEY_ENV

    team_env = "EXAMPLE_TEAM_ID"
    key_value = "doctor-option-key-value"
    team_value = "doctor-option-team-value"
    world.env[PRIME_KEY_ENV] = key_value
    world.env[team_env] = team_value
    world.env["DG_FAKE"] = PRIME_AGENT
    add_config(
        world,
        f'[targets.metered]\nharness = "{PRIME_AGENT}"\nmodel = "m"\n'
        f'options = {{ provider = "example", key_env = "{PRIME_KEY_ENV}", '
        f'team_env = "{team_env}" }}\n',
    )
    orchestrator = world.orchestrator()
    ran = orchestrator.dg("doctor", "--verbose")
    targets = {target["name"]: target for target in ran.json["targets"]}
    credentials = {row["name"]: row for row in targets["metered"]["credentials"]}
    assert credentials[PRIME_KEY_ENV] == {
        "name": PRIME_KEY_ENV,
        "passed": True,
        "via": "target_option",
    }
    assert credentials[team_env] == {
        "name": team_env,
        "passed": True,
        "via": "target_option",
    }
    text = orchestrator.dg("doctor", "--verbose", json_output=False)
    combined = ran.stdout + ran.stderr + text.stdout + text.stderr
    assert key_value not in combined
    assert team_value not in combined
    assert f"{PRIME_KEY_ENV}=passed:via=target_option" in combined
    assert f"{team_env}=passed:via=target_option" in combined


def test_doctor_login_probe_uses_the_worker_allowlist(world: World) -> None:
    bindir = world.root / "bin"
    bindir.mkdir()
    seen = world.root / "codex-env.json"
    write_codex_recording_env(bindir / "codex", seen)
    world.env["PATH"] = f"{bindir}:/usr/bin:/bin"
    world.env["DG_FAKE"] = "codex"
    world.env["ORCHESTRATOR_ONLY"] = "dropped"
    add_config(world, '[targets.astra]\nharness = "codex"\nmodel = "gpt"\n')
    orchestrator = world.orchestrator()
    ran = orchestrator.dg("doctor", "--verbose")
    assert ran.code == 0, ran
    probe = json.loads(seen.read_text())
    assert probe["DG_STATE_DIR"] == world.env["DG_STATE_DIR"]
    assert "ORCHESTRATOR_ONLY" not in probe


def test_doctor_reports_a_missing_fake_binary(world: World) -> None:
    world.env["DG_FAKE_BINARY"] = str(world.root / "missing")
    orchestrator = world.orchestrator()
    ran = orchestrator.dg("doctor", "--verbose")
    assert ran.code == 1, ran
    targets = {target["name"]: target for target in ran.json["targets"]}
    assert targets["fake"]["status"] == "binary"
    assert targets["fake"]["binary"]["state"] == "missing"


def test_doctor_exits_zero_when_every_target_is_ready(world: World) -> None:
    from delegate.stats import read_output

    metrics = world.root / "metrics"
    world.env["DG_METRICS_DIR"] = str(metrics)
    orchestrator = world.orchestrator()
    ran = orchestrator.dg("doctor", "--verbose")
    assert ran.code == 0, ran
    assert ran.json["ok"] is True
    assert all(target["ready"] for target in ran.json["targets"])
    assert ran.json["next"].startswith("dg delegate ")
    assert not Path(world.env["DG_STATE_DIR"]).exists()
    [call] = read_output(metrics)
    assert (call["command"], call["chars"]) == ("doctor", len(ran.stdout))


def test_doctor_reports_a_route_whose_key_variable_is_unset(world: World) -> None:
    sessions = world.root / "sessions"
    add_config(
        world,
        '[routes.gt]\nkind = "gemini-translator"\nupstream = "http://127.0.0.1:9"\n'
        'key_env = "EXAMPLE_API_KEY"\nmodels = { "gemini-x" = "upstream-x" }\n'
        '[targets.down]\nharness = "fake"\nroute = "gt"\nmodel = "scripted"\n'
        f'options = {{ sessions = "{sessions}" }}\n',
    )
    orchestrator = world.orchestrator()
    ran = orchestrator.dg("doctor", "--verbose")
    assert ran.code == 1, ran
    targets = {target["name"]: target for target in ran.json["targets"]}
    assert targets["down"]["status"] == "route"
    assert targets["down"]["route"]["state"] == "missing"
    assert targets["down"]["route"]["detail"] == "EXAMPLE_API_KEY"
    assert targets["down"]["next"] == "dg config check"


def test_doctor_lists_installed_harnesses_without_a_target(world: World) -> None:
    bindir = world.root / "bin"
    bindir.mkdir()
    write_claude(bindir / "claude", CLAUDE_LOGGED_OUT)
    world.env["PATH"] = f"{bindir}:/usr/bin:/bin"
    world.env["DG_FAKE"] = "claude"
    orchestrator = world.orchestrator()
    ran = orchestrator.dg("doctor", "--verbose")
    assert ran.code == 0, ran
    rows = {row["harness"]: row for row in ran.json["harnesses"]}
    assert rows["claude"]["binary"] == str(bindir / "claude")
    assert rows["claude"]["version"] == "9.9.9"


@pytest.mark.linux
def test_failing_sandbox_probe_marks_doctor_and_capabilities_not_ready(world: World) -> None:
    error_line = "bwrap: Failed to make / slave: Permission denied"
    bindir = world.root / "bin"
    bindir.mkdir()
    write_codex(bindir / "codex", CODEX_LOGGED_IN, sandbox_error=f"{error_line}\nsecond line\n")
    world.env["PATH"] = f"{bindir}:/usr/bin:/bin"
    world.env["DG_FAKE"] = "codex"
    add_config(
        world,
        '[targets.boxed]\nharness = "codex"\nmodel = "gpt"\npermissions = "auto"\n'
        '[targets.unboxed]\nharness = "codex"\nmodel = "gpt"\npermissions = "full-access"\n',
    )
    orchestrator = world.orchestrator()
    doc = orchestrator.dg("doctor", "--verbose")
    assert doc.code == 1, doc
    doc_targets = {target["name"]: target for target in doc.json["targets"]}
    assert doc_targets["boxed"]["ready"] is False
    assert doc_targets["boxed"]["status"] == "sandbox"
    assert doc_targets["boxed"]["sandbox"]["state"] == "error"
    assert doc_targets["boxed"]["sandbox"]["detail"] == error_line
    assert doc_targets["boxed"]["next"] != "dg config check"
    assert 'targets.boxed.permissions = "full-access"' in doc_targets["boxed"]["next"]
    assert doc.json["next"] == doc_targets["boxed"]["next"]
    assert doc_targets["unboxed"]["ready"] is True

    caps = orchestrator.dg("capabilities")
    assert caps.code == 0, caps
    caps_targets = {target["name"]: target for target in caps.json["targets"]}
    assert caps_targets["boxed"]["ready"] is False
    assert error_line in caps_targets["boxed"]["reason"]
    assert caps_targets["boxed"]["next"] == "dg doctor boxed"
    assert caps_targets["unboxed"]["ready"] is True
    assert caps_targets["unboxed"].get("reason") is None
    assert caps_targets["unboxed"].get("next") is None


def test_capabilities_reports_down_route_and_ready_target(world: World) -> None:
    sessions = world.root / "sessions"
    world.env["EXAMPLE_API_KEY"] = ROUTE_KEY
    add_config(
        world,
        '[routes.gt]\nkind = "gemini-translator"\nupstream = "http://127.0.0.1:9"\n'
        'key_env = "EXAMPLE_API_KEY"\nmodels = { "gemini-x" = "upstream-x" }\n'
        '[targets.down]\nharness = "fake"\nroute = "gt"\nmodel = "scripted"\n'
        f'options = {{ sessions = "{sessions}" }}\n',
    )
    orchestrator = world.orchestrator()
    caps = orchestrator.dg("capabilities")
    assert caps.code == 0, caps
    targets = {target["name"]: target for target in caps.json["targets"]}
    assert targets["fake"]["ready"] is True
    assert targets["fake"].get("reason") is None
    assert targets["fake"].get("next") is None
    assert targets["down"]["ready"] is False
    assert targets["down"]["reason"] == "route:down"
    assert targets["down"]["next"] == "dg route start gt"


@pytest.mark.linux
def test_mcp_capabilities_reports_down_route_and_failing_sandbox(world: World) -> None:
    import asyncio
    from types import SimpleNamespace
    from typing import Any, cast

    from delegate import registry
    from delegate.config import load_config
    from delegate.delegate import Services
    from delegate.mcp_server import Tools
    from delegate.model import Owner
    from delegate.store import Store
    from delegate.types import ProcRef

    error_line = "bwrap: Failed to make / slave: Permission denied"
    sessions = world.root / "sessions"
    bindir = world.root / "bin"
    bindir.mkdir()
    write_codex(bindir / "codex", CODEX_LOGGED_IN, sandbox_error=f"{error_line}\n")
    env = {
        **world.env,
        "PATH": f"{bindir}:/usr/bin:/bin",
        "DG_FAKE": "codex",
        "EXAMPLE_API_KEY": ROUTE_KEY,
    }
    add_config(
        world,
        '[routes.gt]\nkind = "gemini-translator"\nupstream = "http://127.0.0.1:9"\n'
        'key_env = "EXAMPLE_API_KEY"\nmodels = { "gemini-x" = "upstream-x" }\n'
        '[targets.down]\nharness = "fake"\nroute = "gt"\nmodel = "scripted"\n'
        f'options = {{ sessions = "{sessions}" }}\n'
        '[targets.boxed]\nharness = "codex"\nmodel = "gpt"\npermissions = "auto"\n',
    )
    config = load_config(environ=env)
    services = Services(
        config=config,
        store=Store(Path(env["DG_STATE_DIR"])),
        harnesses=registry.harnesses(env),
        routes=registry.routes(config, env),
        spawn=lambda _: True,
        environ=env,
    )
    owner = Owner(
        proc=ProcRef(pid=1, start_key="k", started=0.0, pgid=1, host="localhost"),
        harness="fake",
        parent_thread=None,
        session="s",
    )
    ctx: Any = SimpleNamespace(request_context=SimpleNamespace(meta=None))
    result = asyncio.run(Tools(services, owner).capabilities(cast(Any, ctx)))
    targets = {target["name"]: target for target in result["targets"]}
    assert targets["fake"]["ready"] is True
    assert targets["down"]["ready"] is False
    assert targets["down"]["reason"] == "route:down"
    assert targets["down"]["next"] == "dg route start gt"
    assert targets["boxed"]["ready"] is False
    assert error_line in (targets["boxed"]["reason"] or "")
    assert targets["boxed"]["next"] == "dg doctor boxed"


def test_readiness_timeout_reports_timeout_and_doctor_next(world: World) -> None:
    import asyncio
    import time
    from collections.abc import Mapping
    from typing import Any, cast

    from delegate import registry
    from delegate.config import Target, load_config
    from delegate.delegate import probe_targets_readiness
    from delegate.routes.base import Route, RouteEnv

    class SlowRoute(Route):
        async def health(self) -> None:
            await asyncio.sleep(1.0)

        def env(self, target: Target) -> RouteEnv:
            return RouteEnv()

    add_config(
        world,
        '[routes.slow]\nkind = "direct"\nupstream = "https://example.com/v1"\n'
        '[targets.slowroute]\nharness = "fake"\nroute = "slow"\nmodel = "scripted"\n'
        '[targets.slowbox]\nharness = "fake"\nmodel = "scripted"\npermissions = "auto"\n',
    )
    config = load_config(environ=world.env)
    harnesses = registry.harnesses(world.env)
    worker = harnesses["fake"].worker
    original_probe = worker.sandbox_probe

    def slow_probe(platform: str, environ: Mapping[str, str], timeout_s: float) -> str | None:
        time.sleep(0.2)
        return None

    cast(Any, worker).sandbox_probe = slow_probe
    try:
        routes = {**registry.routes(config, world.env), "slow": SlowRoute()}
        result = asyncio.run(
            probe_targets_readiness(
                [
                    (config.targets["slowroute"], "auto"),
                    (config.targets["slowbox"], "auto"),
                ],
                config,
                harnesses,
                routes,
                world.env,
                timeout_s=0.05,
            )
        )
    finally:
        cast(Any, worker).sandbox_probe = original_probe
    assert result["slowroute"].ready is False
    assert result["slowroute"].reason == "timeout"
    assert result["slowroute"].next == "dg doctor slowroute"
    assert result["slowbox"].ready is False
    assert result["slowbox"].reason == "timeout"
    assert result["slowbox"].next == "dg doctor slowbox"


def test_route_health_http_exception_reports_route_error(world: World) -> None:
    import asyncio
    import http.client

    from delegate import registry
    from delegate.config import Target, load_config
    from delegate.delegate import probe_route, probe_targets_readiness
    from delegate.routes.base import Route, RouteEnv

    class BrokenRoute(Route):
        async def health(self) -> None:
            raise http.client.BadStatusLine("broken")

        def env(self, target: Target) -> RouteEnv:
            return RouteEnv()

    add_config(
        world,
        '[routes.broken]\nkind = "direct"\nupstream = "https://example.com/v1"\n'
        '[targets.broken]\nharness = "fake"\nroute = "broken"\nmodel = "scripted"\n',
    )
    config = load_config(environ=world.env)
    harnesses = registry.harnesses(world.env)
    broken = BrokenRoute()
    route_result = asyncio.run(probe_route("broken", broken, config.routes["broken"], world.env))
    assert route_result.state == "error"
    assert route_result.detail == "BadStatusLine"
    assert route_result.next == "dg config check"

    readiness = asyncio.run(
        probe_targets_readiness(
            [(config.targets["broken"], "auto")],
            config,
            harnesses,
            {**registry.routes(config, world.env), "broken": broken},
            world.env,
        )
    )
    assert readiness["broken"].ready is False
    assert readiness["broken"].reason == "route:error:BadStatusLine"
    assert readiness["broken"].next == "dg config check"


@pytest.mark.linux
def test_doctor_uses_caller_mode_for_sandbox_probe(world: World) -> None:
    bindir = world.root / "bin"
    bindir.mkdir()
    write_codex(bindir / "codex", CODEX_LOGGED_IN, sandbox_error="bwrap: failed\n")
    world.env["PATH"] = f"{bindir}:/usr/bin:/bin"
    world.env["DG_FAKE"] = "codex"
    add_config(
        world,
        '[targets.inherited]\nharness = "codex"\nmodel = "gpt"\n',
    )
    orchestrator = world.orchestrator("--mode", "auto")
    doc = orchestrator.dg("doctor", "inherited", "--verbose")
    assert doc.code == 1, doc
    assert doc.json["targets"][0]["ready"] is False
    assert doc.json["targets"][0]["sandbox"]["state"] == "error"

    caps = orchestrator.dg("capabilities")
    assert caps.code == 0, caps
    caps_targets = {target["name"]: target for target in caps.json["targets"]}
    assert caps_targets["inherited"]["ready"] is False
    assert "bwrap: failed" in caps_targets["inherited"]["reason"]


@pytest.mark.linux
def test_passing_sandbox_probe_marks_doctor_and_capabilities_ready(world: World) -> None:
    bindir = world.root / "bin"
    bindir.mkdir()
    write_codex(bindir / "codex", CODEX_LOGGED_IN)
    world.env["PATH"] = f"{bindir}:/usr/bin:/bin"
    world.env["DG_FAKE"] = "codex"
    add_config(
        world,
        '[targets.boxed]\nharness = "codex"\nmodel = "gpt"\npermissions = "auto"\n',
    )
    orchestrator = world.orchestrator()
    doc = orchestrator.dg("doctor", "boxed", "--verbose")
    assert doc.code == 0, doc
    assert doc.json["targets"][0]["ready"] is True
    assert doc.json["targets"][0]["sandbox"]["state"] == "ok"

    caps = orchestrator.dg("capabilities")
    assert caps.code == 0, caps
    caps_targets = {target["name"]: target for target in caps.json["targets"]}
    assert caps_targets["boxed"]["ready"] is True
    assert caps_targets["boxed"].get("reason") is None
    assert caps_targets["boxed"].get("next") is None
