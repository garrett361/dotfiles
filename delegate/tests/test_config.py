import secrets
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from delegate.config import (
    CONFIG_ENV,
    Config,
    ConfigError,
    ConfigIssue,
    Limits,
    RouteConfig,
    Target,
    check_config,
    config_path,
    load_config,
    resolve_secret,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "config.toml"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_a_missing_config_file_means_the_defaults(tmp_path: Path) -> None:
    assert load_config(tmp_path / "absent.toml", environ={}) == Config()


def test_the_config_path_comes_from_the_environment_or_the_default(tmp_path: Path) -> None:
    assert config_path({CONFIG_ENV: str(tmp_path / "c.toml")}) == tmp_path / "c.toml"
    assert config_path({}) == Path("~/.config/delegate/config.toml").expanduser()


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
    assert config.targets["fast"].ignore_mode_ceiling
    assert config.harnesses["agy"].route == "example"
    assert config.limits == Limits()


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


def test_a_missing_variable_names_the_variable(tmp_path: Path) -> None:
    path = write(tmp_path, '[routes.r]\nkind = "k"\nheaders = { "X-Team" = "$EXAMPLE_TEAM_ID" }\n')
    with pytest.raises(ConfigError) as refused:
        load_config(path, environ={})
    assert refused.value.issues == (
        ConfigIssue(
            kind="missing_variable", where="routes.r.headers.X-Team", detail="EXAMPLE_TEAM_ID"
        ),
    )


REFUSALS = {
    "a key value in key_env": (
        '[routes.r]\nkind = "k"\nkey_env = "q8Zr2-L.mP"\n',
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
        '[routes.r]\nkind = "k"\nheaders = { Authorization = "Bearer $T" }\n',
        ConfigIssue(kind="literal_key", where="routes.r.headers.Authorization"),
    ),
    "an unknown field": (
        '[limits]\nmax_mode = "auto"\nmax_moed = "auto"\n',
        ConfigIssue(
            kind="invalid_value", where="limits.max_moed", detail="Unexpected keyword argument"
        ),
    ),
    "an unknown mode": (
        '[targets.t]\nharness = "h"\nmodel = "m"\nmode_limit = "yolo"\n',
        ConfigIssue(
            kind="invalid_value",
            where="targets.t.mode_limit",
            detail="Input should be 'approval-required', 'auto-accept-edits', 'auto' "
            "or 'full-access'",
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
    config, issues = check_config(write(tmp_path, text), environ={"EXAMPLE_TOKEN": "x", "T": "y"})
    assert config is None
    assert issues == (issue,)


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
        resolve_secret("EXAMPLE_API_KEY", {CONFIG_ENV: str(tmp_path / "c.toml")})
    assert refused.value.issues == (
        ConfigIssue(kind="missing_variable", where="EXAMPLE_API_KEY", detail="EXAMPLE_API_KEY"),
    )
