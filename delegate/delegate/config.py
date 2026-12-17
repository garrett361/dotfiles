"""Target, Limits and load_config()."""

import math
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from delegate.types import FORBID, RUNTIME_MODES, ConfigIssueKind, Effort, Permissions

if TYPE_CHECKING:
    from pydantic import SecretStr, TypeAdapter

CONFIG_DIR_ENV = "DG_CONFIG_DIR"
CONFIG_HOME_ENV = "XDG_CONFIG_HOME"
DEFAULT_CONFIG_HOME = Path("~/.config")
CONFIG_DIR_NAME = "delegate"
CONFIG_FILE = "config.toml"
LOCAL_CONFIG_FILE = "config.local.toml"
NATIVE_ROUTE = "native"
ROUTE_KINDS = {
    "direct": ("delegate.routes.native", "DirectRoute"),
    "gemini-translator": ("delegate.routes.gemini_translator", "GeminiTranslatorRoute"),
}
ENTRY_SECTIONS = ("targets", "routes", "harnesses")
NAMED_SECTIONS = ("targets", "routes")
ROUTED_SECTIONS = ("targets", "harnesses")
UNAVAILABLE = "unavailable"
ENV_SUFFIX = "_env"
RESERVED = "reserved"

ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
REFERENCE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
SECRET_FIELD = re.compile(
    r"(?i)(?:^|[_-])(?:api[_-]?key|key|token|secret|password|passwd|auth|authorization"
    r"|credentials?|cookie)$"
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
    effort: Effort | None = None
    permissions: Permissions | None = None
    note: str = ""
    stall_s: float | None = None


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

    max_permissions: Permissions = "auto"
    unknown_parent_permissions: Permissions = "auto"
    max_depth: int = 1
    max_running: int = 8
    idle_close_s: int = 120
    stall_s: float = 600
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
    models: Mapping[str, str] = field(default_factory=dict)
    prices: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Config:
    __pydantic_config__ = FORBID

    limits: Limits = field(default_factory=Limits)
    targets: Mapping[str, Target] = field(default_factory=dict)
    harnesses: Mapping[str, HarnessDefaults] = field(default_factory=dict)
    routes: Mapping[str, RouteConfig] = field(default_factory=dict)
    metrics_dir: Path | None = None
    prompts_dir: Path | None = None
    unavailable: Mapping[str, str] = field(default_factory=dict)
    variables: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True, slots=True)
class ConfigIssue:
    """One problem in the config; credential warns, unavailable drops one entry, the rest refuse."""

    kind: ConfigIssueKind
    where: str
    detail: str = ""

    @property
    def refuses(self) -> bool:
        return self.kind not in ("credential", "unavailable", "unknown_harness")


class ConfigError(Exception):
    """The config was refused; its issues name places and variables, never values."""

    def __init__(self, path: Path, issues: tuple[ConfigIssue, ...]) -> None:
        super().__init__(str(path), issues)
        self.path = path
        self.issues = issues


def config_dir(environ: Mapping[str, str] | None = None) -> Path:
    """The config folder: DG_CONFIG_DIR (which --config-dir sets), else XDG_CONFIG_HOME/delegate."""
    env = os.environ if environ is None else environ
    if env.get(CONFIG_DIR_ENV):
        return Path(env[CONFIG_DIR_ENV]).expanduser()
    return Path(env.get(CONFIG_HOME_ENV) or DEFAULT_CONFIG_HOME).expanduser() / CONFIG_DIR_NAME


def config_path(environ: Mapping[str, str] | None = None) -> Path:
    return config_dir(environ) / CONFIG_FILE


def load_config(path: Path | None = None, environ: Mapping[str, str] | None = None) -> Config:
    """Parse and validate the config, raising ConfigError if any issue refuses it."""
    config, issues = check_config(path, environ)
    if config is None:
        refusing = tuple(issue for issue in issues if issue.refuses)
        raise ConfigError(Path(failed_config_path(refusing, path, environ)), refusing)
    return config


def config_label(path: Path | None = None, environ: Mapping[str, str] | None = None) -> str:
    """The config path, or both paths when config.local.toml is present."""
    resolved = path or config_path(environ)
    local = resolved.parent / LOCAL_CONFIG_FILE
    if local.exists() or local.is_symlink():
        return f"{resolved} + {LOCAL_CONFIG_FILE}"
    return str(resolved)


def failed_config_path(
    issues: tuple[ConfigIssue, ...],
    path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """The unreadable file when that is the only issue, else config_label."""
    if len(issues) == 1 and issues[0].kind == "unreadable":
        return issues[0].where
    return config_label(path, environ)


def merge_tables(base: Mapping[str, object], overlay: Mapping[str, object]) -> dict[str, object]:
    """Deep-merge TOML tables; non-table values in overlay replace base."""
    merged = dict(base)
    for key, value in overlay.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = merge_tables(existing, value)
        else:
            merged[key] = value
    return merged


def check_config(
    path: Path | None = None, environ: Mapping[str, str] | None = None
) -> tuple[Config | None, tuple[ConfigIssue, ...]]:
    """The config, or None if refused, with every issue found; what `dg config check` reports."""
    env = os.environ if environ is None else environ
    resolved = path or config_path(env)
    folder = resolved.parent
    local = folder / LOCAL_CONFIG_FILE
    folder_missing = not folder.is_dir() and (bool(env.get(CONFIG_DIR_ENV)) or folder.is_symlink())
    file_missing = not resolved.exists() and not resolved.is_symlink()
    local_present = local.exists() or local.is_symlink()
    if path is None and not folder_missing and file_missing:
        if not local_present:
            return Config(), ()
        raw: dict[str, object] = {}
    else:
        try:
            raw = tomllib.loads(resolved.read_text())
        except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
            return None, (ConfigIssue(kind="unreadable", where=str(resolved), detail=str(error)),)
    issues: list[ConfigIssue] = []
    issues += retired_key_issues(raw)
    if local_present:
        try:
            local_raw = tomllib.loads(local.read_text())
        except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
            return None, (ConfigIssue(kind="unreadable", where=str(local), detail=str(error)),)
        issues += retired_key_issues(local_raw)
        raw = merge_tables(raw, local_raw)
    shaped, unavailable = expand_config(raw, env, issues)
    issues += [
        ConfigIssue(kind="unavailable", where=entry, detail=variable)
        for entry, variable in unavailable.items()
    ]
    if any(issue.refuses for issue in issues):
        return None, tuple(issues)
    config = build(shaped, issues)
    if config is not None:
        config = replace(
            config,
            unavailable=unavailable,
            variables=tuple(sorted(referenced_variables(raw, env))),
        )
        issues += unknown_routes(config)
        for section, entries in (("targets", config.targets), ("harnesses", config.harnesses)):
            for name, entry in entries.items():
                if entry.model is not None and not entry.model.strip():
                    issues.append(
                        ConfigIssue(kind="invalid_value", where=f"{section}.{name}.model")
                    )
        for name, route in config.routes.items():
            if (
                name == NATIVE_ROUTE
                or not re.fullmatch(r"[A-Za-z0-9._-]+", name)
                or name in (".", "..")
            ):
                issues.append(
                    ConfigIssue(kind="invalid_value", where=f"routes.{name}", detail=name)
                )
            if (
                route.upstream is not None or route.kind == "gemini-translator"
            ) and not valid_endpoint(route.upstream):
                issues.append(ConfigIssue(kind="invalid_value", where=f"routes.{name}.upstream"))

        intervals = {"limits.stall_s": config.limits.stall_s} | {
            f"targets.{name}.stall_s": target.stall_s
            for name, target in config.targets.items()
            if target.stall_s is not None
        }
        for where, interval in intervals.items():
            if not math.isfinite(interval) or interval <= 0:
                issues.append(ConfigIssue(kind="invalid_value", where=where, detail=str(interval)))

        for name, minimum in (
            ("max_depth", 1),
            ("max_running", 1),
            ("idle_close_s", 0),
            ("result_budget_bytes", 1),
            ("max_cost_usd", 0),
        ):
            value = getattr(config.limits, name)
            if value is not None and (not math.isfinite(value) or value < minimum):
                issues.append(
                    ConfigIssue(
                        kind="invalid_value",
                        where=f"limits.{name}",
                        detail=f"{value}; >= {minimum}",
                    )
                )
        issues += [
            ConfigIssue(kind="invalid_value", where=f"routes.{name}.prices", detail="upstream")
            for name, route in config.routes.items()
            if route.prices == "upstream" and not valid_endpoint(route.upstream)
        ]
        issues += [
            ConfigIssue(
                kind="invalid_value",
                where=f"routes.{name}.kind",
                detail=f"{route.kind}: {', '.join(ROUTE_KINDS)}",
            )
            for name, route in config.routes.items()
            if route.kind not in ROUTE_KINDS
        ]
        issues += pinned_mode_issues(config)
    refused = any(issue.refuses for issue in issues)
    return (None if refused else config), tuple(issues)


def valid_endpoint(endpoint: str | None) -> bool:
    if endpoint is None:
        return False
    try:
        parsed = urlsplit(endpoint)
        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.hostname)
            and (parsed.port is None or parsed.port > 0)
        )
    except ValueError:
        return False


def expand_config(
    raw: Mapping[str, object], env: Mapping[str, str], issues: list[ConfigIssue]
) -> tuple[dict[str, object], dict[str, str]]:
    """Expand every reference; an entry with an unset variable moves to the unavailable map."""
    shaped: dict[str, object] = {}
    unavailable: dict[str, str] = {}
    for section, value in raw.items():
        if section == UNAVAILABLE:
            issues.append(ConfigIssue(kind="invalid_value", where=section, detail=RESERVED))
        if section not in ENTRY_SECTIONS or not isinstance(value, dict):
            shaped[section] = expand_tree(value, (section,), env, issues)
            continue
        entries: dict[str, object] = {}
        for name, table in value.items():
            found: list[ConfigIssue] = []
            expanded = expand_tree({name: table}, (section,), env, found)
            missing = [issue.detail for issue in found if issue.kind == "missing_variable"]
            issues += [issue for issue in found if issue.kind != "missing_variable"]
            if missing:
                unavailable[f"{section}.{entry_label(name, env)}"] = missing[0]
            elif isinstance(expanded, dict):
                entries |= expanded
        shaped[section] = entries
    for section in ROUTED_SECTIONS:
        routed = shaped.get(section)
        if not isinstance(routed, dict):
            continue
        for name, table in list(routed.items()):
            route = table.get("route") if isinstance(table, dict) else None
            if f"routes.{route}" in unavailable:
                unavailable[f"{section}.{name}"] = unavailable[f"routes.{route}"]
                del routed[name]
    return shaped, unavailable


def referenced_variables(value: object, env: Mapping[str, str], key: str = "") -> frozenset[str]:
    """Every variable the config names: its references, and the variable each *_env field holds."""
    if isinstance(value, dict):
        return frozenset().union(
            *(
                referenced_variables(name, env)
                | referenced_variables(item, env, resolved(name, env) or "")
                for name, item in value.items()
            )
        )
    if isinstance(value, list):
        return frozenset().union(*(referenced_variables(item, env, key) for item in value))
    if not isinstance(value, str):
        return frozenset()
    names = {first or second for first, second in REFERENCE.findall(value)}
    held = resolved(value, env) if key.endswith(ENV_SUFFIX) else None
    if held is not None and ENV_NAME.fullmatch(held):
        names.add(held)
    return frozenset(names)


def resolved(text: str, env: Mapping[str, str]) -> str | None:
    """The text with its references expanded, or None when any of them is unset."""
    names = [first or second for first, second in REFERENCE.findall(text)]
    if any(name not in env for name in names):
        return None
    return REFERENCE.sub(lambda match: env[match.group(1) or match.group(2)], text)


def entry_label(name: str, env: Mapping[str, str]) -> str:
    """The entry's name with set variables expanded, or as written if it would show a secret."""
    label = REFERENCE.sub(lambda match: env.get(match.group(1) or match.group(2), match[0]), name)
    return name if CREDENTIAL.search(label) else label


def expand_tree(
    value: object,
    where: tuple[str, ...],
    env: Mapping[str, str],
    issues: list[ConfigIssue],
    field: str = "",
) -> object:
    if isinstance(value, dict):
        expanded = {}
        for key, item in value.items():
            place = (*where, key)
            name = expand(key, ".".join(place), env, issues)
            refusal = secret_issue(key, name, ".".join(place))
            if refusal is None and (SECRET_FIELD.search(key) or SECRET_FIELD.search(name)):
                refusal = ConfigIssue(kind="literal_key", where=".".join(place))
            if refusal is not None:
                issues.append(refusal)
                continue
            if CREDENTIAL.search(key):
                issues.append(ConfigIssue(kind="credential", where=".".join(place)))
            expanded[name] = expand_tree(item, place, env, issues, name)
        return expanded
    if not isinstance(value, str):
        return value
    place = ".".join(where)
    if (field or where[-1]).endswith(ENV_SUFFIX):
        known = len(issues)
        name = expand(value, place, env, issues)
        if len(issues) > known:
            return value
        refusal = secret_issue(value, name, place)
        if refusal is None and (CREDENTIAL.search(name) or not ENV_NAME.fullmatch(name)):
            refusal = ConfigIssue(kind="literal_key", where=place)
        if refusal is not None:
            issues.append(refusal)
            return value
        return name
    if CREDENTIAL.search(value):
        issues.append(ConfigIssue(kind="credential", where=place))
        return value
    expanded = expand(value, place, env, issues)
    refusal = secret_issue(value, expanded, place)
    if refusal is not None:
        issues.append(refusal)
        return value
    return expanded


def secret_issue(raw: str, expanded: str, place: str) -> ConfigIssue | None:
    """A secret_reference issue when raw's references expand to credential-looking text."""
    names = [a or b for a, b in REFERENCE.findall(raw)]
    if names and CREDENTIAL.search(expanded) and not CREDENTIAL.search(raw):
        return ConfigIssue(kind="secret_reference", where=place, detail=", ".join(names))
    return None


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
    for section in NAMED_SECTIONS:
        tables = shaped.get(section)
        if isinstance(tables, dict):
            shaped[section] = {
                name: {**table, "name": name} if isinstance(table, dict) else table
                for name, table in tables.items()
            }
    targets = shaped.get("targets")
    if isinstance(targets, dict):
        for name, table in targets.items():
            if not isinstance(table, dict) or "effort" not in table:
                continue
            effort = table["effort"]
            if isinstance(effort, bool) or (isinstance(effort, str) and not effort.strip()):
                issues.append(
                    ConfigIssue(
                        kind="invalid_value",
                        where=f"targets.{name}.effort",
                        detail="invalid effort",
                    )
                )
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


RETIRED_LIMIT_KEYS = ("max_mode", "default_runtime_mode")
RETIRED_TARGET_KEYS = ("mode", "ignore_mode_ceiling", "mode_limit")


def retired_key_issues(raw: Mapping[str, object]) -> list[ConfigIssue]:
    found: list[ConfigIssue] = []
    limits = raw.get("limits")
    if isinstance(limits, dict):
        for key in RETIRED_LIMIT_KEYS:
            if key in limits:
                found.append(ConfigIssue(kind="invalid_value", where=f"limits.{key}", detail=key))
    targets = raw.get("targets")
    if isinstance(targets, dict):
        for name, table in targets.items():
            if not isinstance(table, dict):
                continue
            for key in RETIRED_TARGET_KEYS:
                if key in table:
                    found.append(
                        ConfigIssue(kind="invalid_value", where=f"targets.{name}.{key}", detail=key)
                    )
    return found


def pinned_mode_issues(config: Config) -> list[ConfigIssue]:
    return [
        ConfigIssue(
            kind="invalid_value",
            where=f"targets.{name}.permissions",
            detail=f"{target.permissions} > {config.limits.max_permissions}",
        )
        for name, target in config.targets.items()
        if target.permissions is not None
        and RUNTIME_MODES.index(target.permissions)
        > RUNTIME_MODES.index(config.limits.max_permissions)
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
