import secrets
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from delegate.config import (
    CONFIG_DIR_ENV,
    Config,
    ConfigError,
    ConfigIssue,
    Limits,
    RouteConfig,
    Target,
    check_config,
    config_dir,
    config_path,
    load_config,
    resolve_secret,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "config.toml"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_a_missing_default_config_means_the_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert load_config(environ={}) == Config()


def dangling_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path | None:
    monkeypatch.setenv("HOME", str(tmp_path))
    link = tmp_path / ".config" / "delegate" / "config.toml"
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / "checkout" / "config.toml")
    return None


def dangling_default_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path | None:
    monkeypatch.setenv("HOME", str(tmp_path))
    link = tmp_path / ".config" / "delegate"
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / "checkout" / "delegate")
    return None


UNREADABLE_PATHS = {
    "a dangling symlink at the default path": (dangling_default, {}),
    "a dangling symlink as the default folder": (dangling_default_folder, {}),
    "a named path that is missing": (lambda tmp, _: tmp / "absent.toml", {}),
    "a DG_CONFIG_DIR folder that is missing": (
        lambda _, __: None,
        {CONFIG_DIR_ENV: "/nonexistent/delegate"},
    ),
}


@pytest.mark.parametrize(
    ("path", "environ"), UNREADABLE_PATHS.values(), ids=UNREADABLE_PATHS.keys()
)
def test_a_config_that_should_exist_but_does_not_is_unreadable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: Callable[[Path, pytest.MonkeyPatch], Path | None],
    environ: dict[str, str],
) -> None:
    config, issues = check_config(path(tmp_path, monkeypatch), environ=environ)
    assert config is None
    assert [issue.kind for issue in issues] == ["unreadable"]


def test_the_config_folder_comes_from_the_environment_or_the_default(tmp_path: Path) -> None:
    assert config_path({CONFIG_DIR_ENV: str(tmp_path)}) == tmp_path / "config.toml"
    assert config_dir({"XDG_CONFIG_HOME": str(tmp_path)}) == tmp_path / "delegate"
    assert config_dir({}) == Path("~/.config/delegate").expanduser()


def test_a_named_folder_without_a_config_file_loads_the_defaults(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("notes for agents\n")
    assert check_config(environ={CONFIG_DIR_ENV: str(tmp_path)}) == (Config(), ())


def test_the_example_config_loads_with_its_variable_set() -> None:
    config = load_config(EXAMPLE, environ={"EXAMPLE_TEAM_ID": "team-7"})
    assert config.routes["example"] == RouteConfig(
        name="example",
        kind="gemini-translator",
        upstream="https://llm.example.com/v1",
        key_env="EXAMPLE_API_KEY",
        headers={"X-Example-Team": "team-7"},
        prices="upstream",
    )
    assert config.targets["astra"].effort == "high"
    assert config.targets["astra"].options == {}
    assert config.targets["fast"].permissions == "full-access"
    assert config.harnesses["agy"].route == "example"
    assert config.limits == Limits(max_permissions="full-access")


EXPANSIONS = {
    "bare reference": ("$MODEL", {"MODEL": "m-1"}, "m-1"),
    "braced reference": ("${MODEL}", {"MODEL": "m-1"}, "m-1"),
    "embedded references": (
        "https://llm.example.com/${PREFIX}/v1/$PATH_PART",
        {"PREFIX": "api", "PATH_PART": "chat"},
        "https://llm.example.com/api/v1/chat",
    ),
    "a dollar not followed by a name stays": ("costs $5", {}, "costs $5"),
    "plain text stays": ("opus", {"MODEL": "m-1"}, "opus"),
}


@pytest.mark.parametrize(
    ("value", "environ", "expected"), EXPANSIONS.values(), ids=EXPANSIONS.keys()
)
def test_every_string_value_may_reference_an_environment_variable(
    tmp_path: Path, value: str, environ: dict[str, str], expected: str
) -> None:
    path = write(
        tmp_path,
        f'[targets.t]\nharness = "h"\nmodel = "{value}"\nnote = "{value}"\n'
        f'options = {{ provider = "{value}" }}\n',
    )
    target = load_config(path, environ=environ).targets["t"]
    assert (target.model, target.note, target.options["provider"]) == (expected,) * 3


SHARED = """
[routes.r]
kind = "direct"
headers = { "X-Team" = "$EXAMPLE_TEAM_ID" }

[harnesses.on-route]
route = "r"

[harnesses.plain]
model = "m"

[targets.on-route]
harness = "h"
model = "m"
route = "r"

[targets.own-variable]
harness = "h"
model = "${EXAMPLE_MODEL}"

[targets.plain]
harness = "h"
model = "m"
"""


def test_an_unset_variable_makes_only_the_entries_that_use_it_unavailable(tmp_path: Path) -> None:
    config, issues = check_config(write(tmp_path, SHARED), environ={})
    assert config is not None
    assert config.unavailable == {
        "routes.r": "EXAMPLE_TEAM_ID",
        "targets.own-variable": "EXAMPLE_MODEL",
        "targets.on-route": "EXAMPLE_TEAM_ID",
        "harnesses.on-route": "EXAMPLE_TEAM_ID",
    }
    assert (set(config.targets), set(config.routes), set(config.harnesses)) == (
        {"plain"},
        set(),
        {"plain"},
    )
    assert {issue.kind for issue in issues} == {"unavailable"}
    environ = {"EXAMPLE_TEAM_ID": "7", "EXAMPLE_MODEL": "m2"}
    everything = load_config(write(tmp_path, SHARED), environ=environ)
    assert (everything.unavailable, len(everything.targets)) == ({}, 3)


def test_an_unset_variable_outside_an_entry_names_the_variable(tmp_path: Path) -> None:
    path = write(tmp_path, '[limits]\nmax_cost_usd = "$EXAMPLE_BUDGET"\n')
    with pytest.raises(ConfigError) as refused:
        load_config(path, environ={})
    assert refused.value.issues == (
        ConfigIssue(kind="missing_variable", where="limits.max_cost_usd", detail="EXAMPLE_BUDGET"),
    )


def test_keys_and_key_env_values_may_be_references(tmp_path: Path) -> None:
    text = (
        '[routes."$EXAMPLE_ROUTE"]\nkind = "direct"\nkey_env = "$EXAMPLE_KEY_NAME"\n'
        'headers = { "$EXAMPLE_HEADER" = "$EXAMPLE_TEAM_ID" }\n'
    )
    environ = {
        "EXAMPLE_ROUTE": "r",
        "EXAMPLE_KEY_NAME": "EXAMPLE_API_KEY",
        "EXAMPLE_HEADER": "X-Team",
        "EXAMPLE_TEAM_ID": "7",
    }
    assert load_config(write(tmp_path, text), environ=environ).routes == {
        "r": RouteConfig(
            name="r", kind="direct", key_env="EXAMPLE_API_KEY", headers={"X-Team": "7"}
        )
    }


def test_the_config_records_every_variable_it_references(tmp_path: Path) -> None:
    text = (
        '[routes."$EXAMPLE_ROUTE"]\nkind = "direct"\nkey_env = "$EXAMPLE_KEY_NAME"\n'
        'headers = { "${EXAMPLE_HEADER}" = "$EXAMPLE_TEAM_ID" }\n'
        '[targets.t]\nharness = "h"\nmodel = "$EXAMPLE_MODEL"\n'
        'options = { team_env = "EXAMPLE_TEAM_VAR" }\n'
        '[targets.gone]\nharness = "h"\nmodel = "$EXAMPLE_UNSET"\n'
    )
    environ = {
        "EXAMPLE_ROUTE": "r",
        "EXAMPLE_KEY_NAME": "EXAMPLE_API_KEY",
        "EXAMPLE_HEADER": "X-Team",
        "EXAMPLE_TEAM_ID": "7",
        "EXAMPLE_MODEL": "m",
    }
    assert load_config(write(tmp_path, text), environ=environ).variables == (
        "EXAMPLE_API_KEY",
        "EXAMPLE_HEADER",
        "EXAMPLE_KEY_NAME",
        "EXAMPLE_MODEL",
        "EXAMPLE_ROUTE",
        "EXAMPLE_TEAM_ID",
        "EXAMPLE_TEAM_VAR",
        "EXAMPLE_UNSET",
    )


def test_a_key_that_expands_to_an_env_field_records_the_variable_it_holds(
    tmp_path: Path,
) -> None:
    text = (
        '[targets.t]\nharness = "h"\nmodel = "m"\n'
        'options = { "$EXAMPLE_FIELD" = "EXAMPLE_API_KEY" }\n'
    )
    environ = {"EXAMPLE_FIELD": "team_env"}
    variables = load_config(write(tmp_path, text), environ=environ).variables
    assert variables == ("EXAMPLE_API_KEY", "EXAMPLE_FIELD")


def test_an_env_field_with_an_unset_reference_records_no_held_variable(tmp_path: Path) -> None:
    text = '[routes.r]\nkind = "direct"\nkey_env = "${EXAMPLE_PREFIX}EXAMPLE_API_KEY"\n'
    environ = {"EXAMPLE_API_KEY": "set by chance"}
    assert check_config(write(tmp_path, text), environ)[0] is not None
    variables = load_config(write(tmp_path, text), environ=environ).variables
    assert variables == ("EXAMPLE_PREFIX",)


REFUSALS = {
    "a key value in key_env": (
        '[routes.r]\nkind = "direct"\nkey_env = "q8Zr2-L.mP"\n',
        ConfigIssue(kind="literal_key", where="routes.r.key_env"),
    ),
    "a key in target options": (
        '[targets.t]\nharness = "h"\nmodel = "m"\noptions = { api_key = "abc" }\n',
        ConfigIssue(kind="literal_key", where="targets.t.options.api_key"),
    ),
    "a key reference outside key_env": (
        '[harnesses.h]\noptions = { token = "$EXAMPLE_TOKEN" }\n',
        ConfigIssue(kind="literal_key", where="harnesses.h.options.token"),
    ),
    "an auth header": (
        '[routes.r]\nkind = "direct"\nheaders = { Authorization = "Bearer $T" }\n',
        ConfigIssue(kind="literal_key", where="routes.r.headers.Authorization"),
    ),
    "an auth header named by a reference": (
        '[routes.r]\nkind = "direct"\nheaders = { "$H" = "x" }\n',
        ConfigIssue(kind="literal_key", where="routes.r.headers.$H"),
    ),
    "an auth option": (
        '[harnesses.h]\noptions = { auth = "x" }\n',
        ConfigIssue(kind="literal_key", where="harnesses.h.options.auth"),
    ),
    "a cookie header": (
        '[routes.r]\nkind = "direct"\nheaders = { Cookie = "x" }\n',
        ConfigIssue(kind="literal_key", where="routes.r.headers.Cookie"),
    ),
    "a key_env reference that expands to a value": (
        '[routes.r]\nkind = "direct"\nkey_env = "$T"\n',
        ConfigIssue(kind="literal_key", where="routes.r.key_env"),
    ),
    "the reserved unavailable table": (
        '[unavailable]\nx = "y"\n',
        ConfigIssue(kind="invalid_value", where="unavailable", detail="reserved"),
    ),
    "an unknown field": (
        '[limits]\nmax_permissions = "auto"\nmax_moed = "auto"\n',
        ConfigIssue(
            kind="invalid_value", where="limits.max_moed", detail="Unexpected keyword argument"
        ),
    ),
    "an unknown permissions value": (
        '[limits]\nmax_permissions = "yolo"\n',
        ConfigIssue(
            kind="invalid_value",
            where="limits.max_permissions",
            detail="Input should be 'approval-required', 'auto-accept-edits', 'auto' "
            "or 'full-access'",
        ),
    ),
    "an unknown pinned permissions": (
        '[targets.t]\nharness = "h"\nmodel = "m"\npermissions = "yolo"\n',
        ConfigIssue(
            kind="invalid_value",
            where="targets.t.permissions",
            detail="Input should be 'approval-required', 'auto-accept-edits', 'auto' "
            "or 'full-access'",
        ),
    ),
    "removed ignore_mode_ceiling": (
        '[targets.t]\nharness = "h"\nmodel = "m"\nignore_mode_ceiling = true\n',
        ConfigIssue(
            kind="invalid_value",
            where="targets.t.ignore_mode_ceiling",
            detail="ignore_mode_ceiling",
        ),
    ),
    "removed target mode": (
        '[targets.t]\nharness = "h"\nmodel = "m"\nmode = "auto"\n',
        ConfigIssue(kind="invalid_value", where="targets.t.mode", detail="mode"),
    ),
    "removed mode_limit": (
        '[targets.t]\nharness = "h"\nmodel = "m"\nmode_limit = "auto"\n',
        ConfigIssue(kind="invalid_value", where="targets.t.mode_limit", detail="mode_limit"),
    ),
    "removed max_mode": (
        '[limits]\nmax_mode = "auto"\n',
        ConfigIssue(kind="invalid_value", where="limits.max_mode", detail="max_mode"),
    ),
    "removed default_runtime_mode": (
        '[limits]\ndefault_runtime_mode = "auto"\n',
        ConfigIssue(
            kind="invalid_value",
            where="limits.default_runtime_mode",
            detail="default_runtime_mode",
        ),
    ),
    "a route no table defines": (
        '[targets.t]\nharness = "h"\nmodel = "m"\nroute = "nowhere"\n',
        ConfigIssue(kind="unknown_route", where="targets.t.route", detail="nowhere"),
    ),
}


@pytest.mark.parametrize(("text", "issue"), REFUSALS.values(), ids=REFUSALS.keys())
def test_the_config_is_refused_with_the_place_of_each_problem(
    tmp_path: Path, text: str, issue: ConfigIssue
) -> None:
    environ = {"EXAMPLE_TOKEN": "x", "T": "y-y", "H": "Authorization"}
    config, issues = check_config(write(tmp_path, text), environ=environ)
    assert config is None
    assert issues == (issue,)


def test_a_key_that_expands_to_an_env_field_must_hold_a_variable_name(tmp_path: Path) -> None:
    text = (
        '[targets.t]\nharness = "h"\nmodel = "m"\noptions = { "$EXAMPLE_FIELD" = "q8Zr2-L.mP" }\n'
    )
    config, issues = check_config(write(tmp_path, text), environ={"EXAMPLE_FIELD": "key_env"})
    assert config is None
    assert issues == (ConfigIssue(kind="literal_key", where="targets.t.options.$EXAMPLE_FIELD"),)


def test_unreadable_toml_is_refused(tmp_path: Path) -> None:
    config, issues = check_config(write(tmp_path, "[limits\n"), environ={})
    assert config is None
    assert [issue.kind for issue in issues] == ["unreadable"]


def test_a_credential_looking_value_warns_but_loads(tmp_path: Path) -> None:
    token = "gh" + "p_" + "a1B2" * 9
    path = write(tmp_path, f'[targets.t]\nharness = "h"\nmodel = "m"\nnote = "{token}"\n')
    config, issues = check_config(path, environ={})
    assert config is not None
    assert issues == (ConfigIssue(kind="credential", where="targets.t.note"),)
    assert load_config(path, environ={}).targets["t"].note == token


def test_target_names_come_from_their_tables(tmp_path: Path) -> None:
    path = write(tmp_path, '[targets.astra]\nharness = "codex"\nmodel = "gpt"\n')
    assert load_config(path, environ={}).targets == {
        "astra": Target(name="astra", harness="codex", model="gpt")
    }


TARGET = '[targets.t]\nharness = "h"\nmodel = "m"\n'
SECRET_PLACES = {
    "an option value": (
        TARGET + 'options = { provider = "$SNEAKY" }\n',
        ConfigIssue(kind="secret_reference", where="targets.t.options.provider", detail="SNEAKY"),
    ),
    "an option key": (
        TARGET + 'options = { "$SNEAKY" = "x" }\n',
        ConfigIssue(kind="secret_reference", where="targets.t.options.$SNEAKY", detail="SNEAKY"),
    ),
    "a header key with a value that would not validate": (
        '[routes.r]\nkind = "direct"\nheaders = { "$SNEAKY" = 5 }\n',
        ConfigIssue(kind="secret_reference", where="routes.r.headers.$SNEAKY", detail="SNEAKY"),
    ),
    "a target name": (
        '[targets."$SNEAKY"]\nharness = "h"\nmodel = "m"\n',
        ConfigIssue(kind="secret_reference", where="targets.$SNEAKY", detail="SNEAKY"),
    ),
    "a route name": (
        '[routes."${SNEAKY}"]\nkind = "direct"\n',
        ConfigIssue(kind="secret_reference", where="routes.${SNEAKY}", detail="SNEAKY"),
    ),
    "a key_env reference": (
        '[routes.r]\nkind = "direct"\nkey_env = "$SNEAKY"\n',
        ConfigIssue(kind="secret_reference", where="routes.r.key_env", detail="SNEAKY"),
    ),
}


@pytest.mark.parametrize(("text", "issue"), SECRET_PLACES.values(), ids=SECRET_PLACES.keys())
def test_a_secret_given_through_a_reference_is_refused_without_its_value(
    tmp_path: Path, text: str, issue: ConfigIssue
) -> None:
    canary = "hf" + "_" + secrets.token_hex(16)
    with pytest.raises(ConfigError) as refused:
        load_config(write(tmp_path, text), environ={"SNEAKY": canary})
    assert refused.value.issues == (issue,)
    assert canary not in str(refused.value)
    assert canary not in repr(refused.value.issues)


def test_a_credential_written_into_key_env_is_a_literal_key(tmp_path: Path) -> None:
    token = "hf" + "_" + "a1B2" * 9
    config, issues = check_config(
        write(tmp_path, f'[routes.r]\nkind = "direct"\nkey_env = "{token}"\n'), environ={}
    )
    assert config is None
    assert issues == (ConfigIssue(kind="literal_key", where="routes.r.key_env"),)


def test_an_unavailable_route_named_by_a_reference_takes_its_targets_with_it(
    tmp_path: Path,
) -> None:
    text = (
        '[routes."$EXAMPLE_ROUTE"]\nkind = "direct"\n'
        'headers = { "X-Team" = "$EXAMPLE_TEAM_ID" }\n\n'
        '[targets.on-route]\nharness = "h"\nmodel = "m"\nroute = "$EXAMPLE_ROUTE"\n\n'
        '[targets.plain]\nharness = "h"\nmodel = "m"\n'
    )
    config = load_config(write(tmp_path, text), environ={"EXAMPLE_ROUTE": "r"})
    assert config.unavailable == {
        "routes.r": "EXAMPLE_TEAM_ID",
        "targets.on-route": "EXAMPLE_TEAM_ID",
    }
    assert set(config.targets) == {"plain"}


def test_a_resolved_secret_never_appears_in_reprs_errors_or_dumps(tmp_path: Path) -> None:
    canary = "canary-" + secrets.token_hex(16)
    environ = {"EXAMPLE_API_KEY": canary, "EXAMPLE_TEAM_ID": "team-7", "DEPTH": canary}
    config = load_config(EXAMPLE, environ=environ)
    secret = resolve_secret(config.routes["example"].key_env or "", environ)
    assert secret.get_secret_value() == canary
    invalid = write(tmp_path, '[limits]\nmax_depth = "$DEPTH"\n')
    with pytest.raises(ConfigError) as refused:
        load_config(invalid, environ=environ)
    seen = [
        repr(secret),
        str(secret),
        repr(config),
        TypeAdapter(Config).dump_json(config).decode(),
        str(refused.value),
        repr(refused.value.issues),
    ]
    assert not [text for text in seen if canary in text]


def test_an_unset_key_variable_is_a_missing_variable(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as refused:
        resolve_secret("EXAMPLE_API_KEY", {CONFIG_DIR_ENV: str(tmp_path)})
    assert refused.value.issues == (
        ConfigIssue(kind="missing_variable", where="EXAMPLE_API_KEY", detail="EXAMPLE_API_KEY"),
    )


def test_local_config_overlay_deep_merges_over_base(tmp_path: Path) -> None:
    write(
        tmp_path,
        '[targets.astra]\nharness = "h"\nmodel = "m"\nnote = "base"\n'
        '[targets.other]\nharness = "h"\nmodel = "m2"\n',
    )
    (tmp_path / "config.local.toml").write_text(
        '[limits]\nmax_permissions = "full-access"\n[targets.astra]\npermissions = "full-access"\n'
    )
    config = load_config(environ={CONFIG_DIR_ENV: str(tmp_path)})
    assert config.targets["astra"] == Target(
        name="astra", harness="h", model="m", note="base", permissions="full-access"
    )
    assert config.targets["other"] == Target(name="other", harness="h", model="m2")


def test_bad_local_config_reports_against_local_file(tmp_path: Path) -> None:
    from delegate import cli

    write(tmp_path, '[targets.astra]\nharness = "h"\nmodel = "m"\n')
    local = tmp_path / "config.local.toml"
    local.write_text("[targets.astra\n")
    with pytest.raises(ConfigError) as unreadable:
        load_config(environ={CONFIG_DIR_ENV: str(tmp_path)})
    assert unreadable.value.path == local
    assert unreadable.value.issues[0].where == str(local)

    local.write_text('[targets.astra]\nmode = "bogus"\n')
    refused = cli.context({CONFIG_DIR_ENV: str(tmp_path)})
    assert isinstance(refused, cli.Refusal)
    assert refused.kind == "config_invalid"
    assert "config.local.toml" in refused.fields["path"]
    assert "config.toml" in refused.fields["path"]


def test_local_config_overlay_reaches_nested_delegation(tmp_path: Path) -> None:
    from delegate import cli
    from delegate.model import Owner, Thread
    from delegate.types import ProcRef, ThreadId

    cfg = tmp_path / "cfg"
    cfg.mkdir()
    write(cfg, '[targets.astra]\nharness = "h"\nmodel = "m"\n')
    (cfg / "config.local.toml").write_text(
        '[limits]\nmax_permissions = "full-access"\n[targets.astra]\npermissions = "full-access"\n'
    )
    state = tmp_path / "state"
    env = {"DG_STATE_DIR": str(state), CONFIG_DIR_ENV: str(cfg)}
    ctx = cli.context(env)
    assert not isinstance(ctx, cli.Refusal)
    proc = ProcRef(pid=1, start_key="1", host="h", started=0.0)
    owner = Owner(proc=proc, harness="h", session="s", parent_thread=None)
    parent = Thread(
        id=ThreadId("a1b2"),
        target=ctx.config.targets["astra"],
        owner=owner,
        cwd=tmp_path,
        runtime_mode="auto",
        interaction_mode="default",
        depth=1,
        max_depth=2,
        created=0.0,
        limits=ctx.config.limits,
        config_dir=cfg,
    )
    ctx.store.thread_dir(parent.id).mkdir(parents=True)
    ctx.store.save(parent)
    child_owner = Owner(proc=proc, harness="h", session="s", parent_thread=parent.id)
    other_cfg = tmp_path / "other-cfg"
    other_cfg.mkdir()
    inner = cli.context({"DG_STATE_DIR": str(state), CONFIG_DIR_ENV: str(other_cfg)})
    assert not isinstance(inner, cli.Refusal)
    nested = cli.rooted(inner, child_owner)
    assert not isinstance(nested, cli.Refusal)
    assert nested.config.targets["astra"].permissions == "full-access"


def test_retired_keys_are_checked_per_layer_and_render_migration_text(tmp_path: Path) -> None:
    from delegate.prompts.render import render_issue

    write(tmp_path, '[limits]\nmax_mode = "auto"\n[targets.a]\nharness = "h"\nmodel = "m"\n')
    (tmp_path / "config.local.toml").write_text('[targets.a]\nmode_limit = "auto"\n')
    config, issues = check_config(environ={CONFIG_DIR_ENV: str(tmp_path)})
    assert config is None
    rendered = {
        issue.where: render_issue(issue, audience_harness=None, prompts_dir=None)
        for issue in issues
    }
    assert "max_permissions" in rendered["limits.max_mode"]
    assert "max_permissions" in rendered["targets.a.mode_limit"]


def test_merged_pin_above_max_permissions_is_refused(tmp_path: Path) -> None:
    write(tmp_path, '[limits]\nmax_permissions = "auto"\n[targets.a]\nharness = "h"\nmodel = "m"\n')
    (tmp_path / "config.local.toml").write_text('[targets.a]\npermissions = "full-access"\n')
    config, issues = check_config(environ={CONFIG_DIR_ENV: str(tmp_path)})
    assert config is None
    assert issues == (
        ConfigIssue(
            kind="invalid_value",
            where="targets.a.permissions",
            detail="full-access > auto",
        ),
    )
