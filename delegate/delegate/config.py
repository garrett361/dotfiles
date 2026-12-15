"""Target, Limits and load_config()."""

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from delegate.types import ConfigIssueKind, RuntimeMode

if TYPE_CHECKING:
    from pydantic import SecretStr, TypeAdapter

CONFIG_ENV = "DG_CONFIG"
DEFAULT_PATH = Path("~/.config/delegate/config.toml")
NATIVE_ROUTE = "native"
FORBID = {"extra": "forbid"}

ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
REFERENCE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
SECRET_FIELD = re.compile(
    r"(?i)(?:^|[_-])(?:api[_-]?key|key|token|secret|password|passwd|authorization|credentials?)$"
)
CREDENTIAL = re.compile(
    r"(?<![A-Za-z0-9])(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}"
    r"|(?<![A-Za-z0-9])(?:gh[pousr]_|github_pat_|hf_|xox[abprs]-|glpat-)[A-Za-z0-9_-]{16,}"
    r"|(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{35}"
    r"|(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\."
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/-]{16,}"
)


@dataclass(frozen=True, kw_only=True, slots=True)
class Target:
    __pydantic_config__ = FORBID

    name: str
    harness: str
    route: str = NATIVE_ROUTE
    model: str
    options: Mapping[str, str] = field(default_factory=dict)
    mode_limit: RuntimeMode = "full-access"
    ignore_mode_ceiling: bool = False
    note: str = ""


@dataclass(frozen=True, kw_only=True, slots=True)
class HarnessDefaults:
    """[harnesses.NAME]: fills in ad hoc --harness and --model delegations."""

    __pydantic_config__ = FORBID

    route: str = NATIVE_ROUTE
    model: str | None = None
    options: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True, slots=True)
class Limits:
    __pydantic_config__ = FORBID

    max_mode: RuntimeMode = "auto"
    default_runtime_mode: RuntimeMode = "auto"
    max_depth: int = 1
    max_running: int = 8
    idle_close_s: int = 1800
    result_budget_bytes: int = 16_000
    max_cost_usd: float | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class RouteConfig:
    """[routes.NAME]: one route instance; its kind decides which other fields it reads."""

    __pydantic_config__ = FORBID

    name: str
    kind: str
    upstream: str | None = None
    key_env: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    prices: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Config:
    __pydantic_config__ = FORBID

    limits: Limits = field(default_factory=Limits)
    targets: Mapping[str, Target] = field(default_factory=dict)
    harnesses: Mapping[str, HarnessDefaults] = field(default_factory=dict)
    routes: Mapping[str, RouteConfig] = field(default_factory=dict)
    prompts_dir: Path | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ConfigIssue:
    """One problem in the config; every kind but credential refuses the config."""

    kind: ConfigIssueKind
    where: str
    detail: str = ""

    @property
    def refuses(self) -> bool:
        return self.kind != "credential"


class ConfigError(Exception):
    """The config was refused; its issues name places and variables, never values."""

    def __init__(self, path: Path, issues: tuple[ConfigIssue, ...]) -> None:
        super().__init__(str(path), issues)
        self.path = path
        self.issues = issues


def config_path(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get(CONFIG_ENV) or DEFAULT_PATH).expanduser()


def load_config(path: Path | None = None, environ: Mapping[str, str] | None = None) -> Config:
    """Parse and validate the config, raising ConfigError if any issue refuses it."""
    resolved = path or config_path(environ)
    config, issues = check_config(resolved, environ)
    if config is None:
        raise ConfigError(resolved, tuple(issue for issue in issues if issue.refuses))
    return config


def check_config(
    path: Path | None = None, environ: Mapping[str, str] | None = None
) -> tuple[Config | None, tuple[ConfigIssue, ...]]:
    """The config, or None if refused, with every issue found; what `dg config check` reports."""
    env = os.environ if environ is None else environ
    resolved = path or config_path(env)
    if not resolved.exists():
        return Config(), ()
    try:
        raw = tomllib.loads(resolved.read_text())
    except (OSError, tomllib.TOMLDecodeError) as error:
        return None, (ConfigIssue(kind="unreadable", where=str(resolved), detail=str(error)),)
    issues: list[ConfigIssue] = []
    expanded = expand_tree(raw, (), env, issues)
    if any(issue.refuses for issue in issues):
        return None, tuple(issues)
    config = build(expanded, issues)
    if config is not None:
        issues += unknown_routes(config)
    refused = any(issue.refuses for issue in issues)
    return (None if refused else config), tuple(issues)


def expand_tree(
    value: object, where: tuple[str, ...], env: Mapping[str, str], issues: list[ConfigIssue]
) -> object:
    if isinstance(value, dict):
        return {key: expand_tree(item, (*where, key), env, issues) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_tree(item, where, env, issues) for item in value]
    if not isinstance(value, str):
        return value
    name = where[-1] if where else ""
    place = ".".join(where)
    if name.endswith("_env"):
        if not ENV_NAME.fullmatch(value):
            issues.append(ConfigIssue(kind="literal_key", where=place))
        return value
    if SECRET_FIELD.search(name):
        issues.append(ConfigIssue(kind="literal_key", where=place))
        return value
    if CREDENTIAL.search(value):
        issues.append(ConfigIssue(kind="credential", where=place))
    return expand(value, place, env, issues)


def expand(text: str, place: str, env: Mapping[str, str], issues: list[ConfigIssue]) -> str:
    def substitute(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        if name not in env:
            issues.append(ConfigIssue(kind="missing_variable", where=place, detail=name))
            return ""
        return env[name]

    return REFERENCE.sub(substitute, text)


@cache
def adapter() -> "TypeAdapter[Config]":
    from pydantic import TypeAdapter

    return TypeAdapter(Config)


def build(raw: object, issues: list[ConfigIssue]) -> Config | None:
    from pydantic import ValidationError

    if not isinstance(raw, dict):
        return None
    shaped = dict(raw)
    for section in ("targets", "routes"):
        tables = shaped.get(section)
        if isinstance(tables, dict):
            shaped[section] = {
                name: {**table, "name": name} if isinstance(table, dict) else table
                for name, table in tables.items()
            }
    if isinstance(shaped.get("prompts_dir"), str):
        shaped["prompts_dir"] = str(Path(shaped["prompts_dir"]).expanduser())
    try:
        return adapter().validate_python(shaped)
    except ValidationError as error:
        issues += [
            ConfigIssue(
                kind="invalid_value",
                where=".".join(str(part) for part in problem["loc"]),
                detail=problem["msg"],
            )
            for problem in error.errors(include_input=False, include_url=False)
        ]
        return None


def unknown_routes(config: Config) -> list[ConfigIssue]:
    uses = [(f"targets.{name}.route", target.route) for name, target in config.targets.items()]
    uses += [
        (f"harnesses.{name}.route", defaults.route) for name, defaults in config.harnesses.items()
    ]
    return [
        ConfigIssue(kind="unknown_route", where=where, detail=route)
        for where, route in uses
        if route != NATIVE_ROUTE and route not in config.routes
    ]


def resolve_secret(env_name: str, environ: Mapping[str, str] | None = None) -> "SecretStr":
    """The value of a *_env reference, held as a SecretStr so it never prints."""
    from pydantic import SecretStr

    env = os.environ if environ is None else environ
    if env_name not in env:
        raise ConfigError(
            config_path(env),
            (ConfigIssue(kind="missing_variable", where=env_name, detail=env_name),),
        )
    return SecretStr(env[env_name])
