"""Structure rules for the package, checked by parsing its source, plus the generic-only scan."""

import ast
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import pytest

from delegate.cli import main

PROJECT = Path(__file__).resolve().parents[1]
PACKAGE = PROJECT / "delegate"
TOP = "delegate"

RANK = {
    "types": 0,
    "config": 1,
    "modes": 1,
    "usage": 1,
    "prompts.keys": 1,
    "model": 2,
    "prompts.render": 2,
    "routes.base": 2,
    "harnesses.base": 3,
    "machine": 3,
    "store": 3,
    "control": 4,
    "env": 4,
    "owner": 4,
    "harnesses.acp": 4,
    "harnesses.claude": 4,
    "harnesses.codex": 4,
    "harnesses.fake": 4,
    "routes.native": 4,
    "routes.gemini_translator": 4,
    "delegate": 5,
    "supervisor": 5,
    "harnesses.agy": 5,
    "harnesses.prime_agent": 5,
    "mcp_server": 6,
    "registry": 6,
    "cli": 7,
    "__main__": 8,
}

EXTENSION_PACKAGES = ("harnesses", "routes")
HEAVY = frozenset({"acp", "claude_agent_sdk", "jsonschema", "mcp", "psutil", "pydantic"})

HARNESS_NAME = re.compile(
    r"(?<![a-z0-9])(claude|codex|agy|antigravity|prime[-_]agent)(?![a-z0-9])", re.IGNORECASE
)
WORD = re.compile(r"[A-Za-z][a-z]*[,.;:!?]?")
PROSE_MIN_WORDS = 3

URL_HOST = re.compile(r"https?://(\[[^\]\s]*\]|[^/\s:\"'<>)\]]+)")
EXAMPLE_HOST = re.compile(
    r"localhost|127\.0\.0\.1|\[::1\]|([\w-]+\.)*example\.(com|org|net)"
    r"|([\w-]+\.)+(example|test|invalid|localhost)",
    re.IGNORECASE,
)
GENERIC_PATTERNS = (
    ("internal model id", re.compile(r"\binternal/[A-Za-z0-9]")),
    (
        "credential-looking value",
        re.compile(
            r"\bsk-[A-Za-z0-9_-]{20,}"
            r"|\bgh[pousr]_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}"
            r"|\bxox[abprs]-[A-Za-z0-9-]{10,}"
            r"|\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{35}|\bhf_[A-Za-z0-9]{30,}"
            r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
            r"|\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\."
            r"|\b(?i:api[_-]?key|secret|token|password)\b[\"']?\s*[:=]\s*[\"']"
            r"(?![A-Z][A-Z0-9_]*[\"'])(?!\$)[^\"'\s]{8,}[\"']"
        ),
    ),
)
GENERIC_SKIP = frozenset({"uv.lock", "tests/test_structure.py"})
SKIP_DIRS = frozenset({"__pycache__", "build", "dist"})

Checker = Callable[[Path], list[str]]


def sources(root: Path) -> Iterator[tuple[str, ast.Module]]:
    for path in sorted(root.rglob("*.py")):
        yield path.relative_to(root).as_posix(), ast.parse(path.read_text())


def modules(root: Path) -> dict[str, Path]:
    return {
        ".".join(path.relative_to(root).with_suffix("").parts): path
        for path in sorted(root.rglob("*.py"))
        if path.name != "__init__.py"
    }


def imports(name: str, tree: ast.Module, known: set[str]) -> set[str]:
    package = name.split(".")[:-1]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                head, _, rest = alias.name.partition(".")
                if head == TOP:
                    found.add(rest)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - node.level + 1]
                base += node.module.split(".") if node.module else []
            elif node.module and node.module.split(".")[0] == TOP:
                base = node.module.split(".")[1:]
            else:
                continue
            for alias in node.names:
                child = ".".join([*base, alias.name])
                found.add(child if child in known else ".".join(base))
    return found & known


def edges(root: Path) -> list[tuple[str, str]]:
    found = modules(root)
    known = set(found)
    return sorted(
        (src, dst)
        for src, path in found.items()
        for dst in imports(src, ast.parse(path.read_text()), known)
    )


def rank_violations(root: Path, ranks: Mapping[str, int]) -> list[str]:
    on_disk = set(modules(root))
    out = [f"{name}: no rank" for name in sorted(on_disk - set(ranks))]
    out += [f"{name}: ranked but not on disk" for name in sorted(set(ranks) - on_disk)]
    out += [
        f"{src} (L{ranks[src]}) imports {dst} (L{ranks[dst]})"
        for src, dst in edges(root)
        if src in ranks and dst in ranks and ranks[dst] >= ranks[src]
    ]
    return out


def wiring_violations(root: Path) -> list[str]:
    out = []
    for src, dst in edges(root):
        if dst == "registry" and src != "cli":
            out.append(f"{src} imports registry; only cli may")
        package, _, name = dst.partition(".")
        own_package = src.partition(".")[0] == package
        if (
            package in EXTENSION_PACKAGES
            and name != "base"
            and src != "registry"
            and not own_package
        ):
            out.append(f"{src} imports {dst}; only registry and {package}/ may")
    return out


def init_violations(root: Path) -> list[str]:
    out = []
    for rel, tree in sources(root):
        body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
        if rel.endswith("__init__.py") and body:
            out.append(f"{rel}: holds code")
    return out


def docstrings(tree: ast.Module) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def string_literals(tree: ast.Module) -> Iterator[tuple[int, str]]:
    skip = docstrings(tree)
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.JoinedStr):
            skip.update(id(child) for child in ast.walk(node))
            parts = [v.value if isinstance(v, ast.Constant) else " {} " for v in node.values]
            yield node.lineno, "".join(str(part) for part in parts)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value


def is_prose(text: str) -> bool:
    return sum(bool(WORD.fullmatch(token)) for token in text.split()) >= PROSE_MIN_WORDS


def string_violations(root: Path) -> list[str]:
    out = []
    for rel, tree in sources(root):
        top = rel.split("/")[0]
        if top == "prompts":
            continue
        for line, text in string_literals(tree):
            if top != "harnesses" and HARNESS_NAME.search(text):
                out.append(f"{rel}:{line}: harness name in {text[:60]!r}")
            if is_prose(text):
                out.append(f"{rel}:{line}: prose-like literal {text[:60]!r}")
    return out


def is_named(node: ast.expr, name: str) -> bool:
    return (isinstance(node, ast.Name) and node.id == name) or (
        isinstance(node, ast.Attribute) and node.attr == name
    )


def is_strict_dataclass(decorator: ast.expr) -> bool:
    if not isinstance(decorator, ast.Call):
        return False
    flags = {k.arg: k.value for k in decorator.keywords}
    return all(
        isinstance(value := flags.get(flag), ast.Constant) and value.value is True
        for flag in ("frozen", "kw_only", "slots")
    )


def dataclass_violations(root: Path) -> list[str]:
    out = []
    for rel, tree in sources(root):
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for decorator in node.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                if is_named(target, "dataclass") and not is_strict_dataclass(decorator):
                    out.append(f"{rel}:{node.lineno}: {node.name} is not frozen, kw_only, slots")
    return out


def ends_in_assert_never(match: ast.Match) -> bool:
    last = match.cases[-1]
    pattern = last.pattern
    if not isinstance(pattern, ast.MatchAs) or pattern.pattern or pattern.name or last.guard:
        return False
    only = last.body[0] if len(last.body) == 1 else None
    return (
        isinstance(only, ast.Expr)
        and isinstance(only.value, ast.Call)
        and is_named(only.value.func, "assert_never")
    )


def match_violations(root: Path) -> list[str]:
    return [
        f"{rel}:{node.lineno}: match does not end in case _: assert_never(...)"
        for rel, tree in sources(root)
        for node in ast.walk(tree)
        if isinstance(node, ast.Match) and not ends_in_assert_never(node)
    ]


def heavy_loaded(code: str) -> set[str]:
    report = "import json, sys; print(json.dumps(sorted(sys.modules)))"
    run = subprocess.run(
        [sys.executable, "-c", f"{code}\n{report}"],
        capture_output=True,
        text=True,
        check=True,
        cwd=PROJECT,
    )
    loaded = json.loads(run.stdout.splitlines()[-1])
    return {name.partition(".")[0] for name in loaded} & HEAVY


def project_files(root: Path) -> Iterator[tuple[str, str]]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS)
        for filename in sorted(filenames):
            path = Path(dirpath, filename)
            try:
                text = path.read_text()
            except UnicodeDecodeError:
                continue
            yield path.relative_to(root).as_posix(), text


def generic_hits(line: str) -> list[str]:
    hits = [label for label, pattern in GENERIC_PATTERNS if pattern.search(line)]
    if any(not EXAMPLE_HOST.fullmatch(host) for host in URL_HOST.findall(line)):
        hits.append("URL to a non-example host")
    return hits


def generic_violations(root: Path) -> list[str]:
    return [
        f"{rel}:{number}: {label}"
        for rel, text in project_files(root)
        if rel not in GENERIC_SKIP
        for number, line in enumerate(text.splitlines(), 1)
        for label in generic_hits(line)
    ]


def load_patterns(path: Path) -> list[tuple[int, re.Pattern[str]]]:
    return [
        (number, re.compile(line))
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if line.strip() and not line.startswith("#")
    ]


def private_violations(root: Path, patterns: list[tuple[int, re.Pattern[str]]]) -> list[str]:
    return [
        f"{rel}:{number}: private pattern on line {pattern_line}"
        for rel, text in project_files(root)
        for number, line in enumerate(text.splitlines(), 1)
        for pattern_line, pattern in patterns
        if pattern.search(line)
    ]


def write_tree(root: Path, files: Mapping[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


PACKAGE_CHECKS: dict[str, Checker] = {
    "ranks": lambda root: rank_violations(root, RANK),
    "wiring": wiring_violations,
    "inits": init_violations,
    "strings": string_violations,
    "dataclasses": dataclass_violations,
    "matches": match_violations,
}


@pytest.mark.parametrize("check", PACKAGE_CHECKS.values(), ids=PACKAGE_CHECKS.keys())
def test_package_follows_rule(check: Checker) -> None:
    assert check(PACKAGE) == []


def ranks(table: Mapping[str, int]) -> Checker:
    return lambda root: rank_violations(root, table)


STRICT = "@dataclass(frozen=True, kw_only=True, slots=True)\nclass A:\n    x: int\n"
EXHAUSTIVE = "match x:\n    case 1:\n        pass\n    case _:\n        assert_never(x)\n"

PLANTED: dict[str, tuple[Checker, dict[str, str], dict[str, str], list[str]]] = {
    "back-edge": (
        ranks({"types": 0, "config": 1}),
        {"types.py": "from delegate import config\n", "config.py": ""},
        {"types.py": "", "config.py": "from delegate import types\n"},
        ["types (L0) imports config (L1)"],
    ),
    "same-rank edge": (
        ranks({"store": 3, "machine": 3}),
        {"store.py": "from .machine import step\n", "machine.py": ""},
        {"store.py": "", "machine.py": ""},
        ["store (L3) imports machine (L3)"],
    ),
    "relative back-edge from a subpackage": (
        ranks({"harnesses.base": 3, "supervisor": 5}),
        {"harnesses/base.py": "from ..supervisor import run\n", "supervisor.py": ""},
        {"harnesses/base.py": "", "supervisor.py": "from .harnesses import base\n"},
        ["harnesses.base (L3) imports supervisor (L5)"],
    ),
    "deferred back-edge": (
        ranks({"types": 0, "cli": 7}),
        {"types.py": "def f():\n    import delegate.cli\n", "cli.py": ""},
        {"types.py": "", "cli.py": "def f():\n    import delegate.types\n"},
        ["types (L0) imports cli (L7)"],
    ),
    "unranked module": (
        ranks({"types": 0}),
        {"types.py": "", "extra.py": ""},
        {"types.py": ""},
        ["extra: no rank"],
    ),
    "registry imported by core": (
        wiring_violations,
        {"registry.py": "", "store.py": "from delegate import registry\n"},
        {"registry.py": "", "store.py": "", "cli.py": "from delegate import registry\n"},
        ["store imports registry; only cli may"],
    ),
    "harness module imported by core": (
        wiring_violations,
        {"harnesses/claude.py": "", "store.py": "from .harnesses.claude import X\n"},
        {
            "harnesses/claude.py": "",
            "harnesses/base.py": "",
            "store.py": "from .harnesses.base import Harness\n",
            "registry.py": "from delegate.harnesses import claude\n",
        },
        ["store imports harnesses.claude; only registry and harnesses/ may"],
    ),
    "route module imported by core": (
        wiring_violations,
        {"routes/native.py": "", "supervisor.py": "import delegate.routes.native\n"},
        {"routes/native.py": "", "routes/other.py": "from . import native\n"},
        ["supervisor imports routes.native; only registry and routes/ may"],
    ),
    "code in an init": (
        init_violations,
        {"harnesses/__init__.py": "from .base import Harness\n"},
        {"harnesses/__init__.py": '"""Harness classes."""\n'},
        ["harnesses/__init__.py: holds code"],
    ),
    "harness name in core": (
        string_violations,
        {"owner.py": 'HOME = "~/.codex"\n'},
        {"owner.py": 'HOME = "~/.config"\n', "harnesses/codex.py": 'HOME = "~/.codex"\n'},
        ["owner.py:1: harness name in '~/.codex'"],
    ),
    "prose in core": (
        string_violations,
        {"store.py": 'def f(t):\n    return f"Task {t} failed to start"\n'},
        {
            "store.py": 'def f(t):\n    """Docstrings may hold prose."""\n    return t\n',
            "prompts/render.py": 'TEXT = "Task failed to start"\n',
        },
        ["store.py:2: prose-like literal 'Task  {}  failed to start'"],
    ),
    "prose in a harness module": (
        string_violations,
        {"harnesses/claude.py": 'SYSTEM = "You are a careful worker"\n'},
        {"harnesses/claude.py": 'FLAGS = ("--print", "--output-format", "stream-json")\n'},
        ["harnesses/claude.py:1: prose-like literal 'You are a careful worker'"],
    ),
    "plain dataclass": (
        dataclass_violations,
        {"types.py": "@dataclass\nclass A:\n    x: int\n"},
        {"types.py": STRICT},
        ["types.py:2: A is not frozen, kw_only, slots"],
    ),
    "partly strict dataclass": (
        dataclass_violations,
        {"types.py": "@dataclasses.dataclass(frozen=True, slots=True)\nclass A:\n    x: int\n"},
        {"types.py": STRICT},
        ["types.py:2: A is not frozen, kw_only, slots"],
    ),
    "match without assert_never": (
        match_violations,
        {"machine.py": "match x:\n    case 1:\n        pass\n    case _:\n        pass\n"},
        {"machine.py": EXHAUSTIVE},
        ["machine.py:1: match does not end in case _: assert_never(...)"],
    ),
    "guarded wildcard": (
        match_violations,
        {"machine.py": "match x:\n    case _ if y:\n        assert_never(x)\n"},
        {"machine.py": EXHAUSTIVE},
        ["machine.py:1: match does not end in case _: assert_never(...)"],
    ),
}


@pytest.mark.parametrize(
    ("check", "bad", "fixed", "expected"), PLANTED.values(), ids=PLANTED.keys()
)
def test_planted_violation_is_reported_and_its_fix_passes(
    tmp_path: Path,
    check: Checker,
    bad: dict[str, str],
    fixed: dict[str, str],
    expected: list[str],
) -> None:
    assert check(write_tree(tmp_path / "bad", bad)) == expected
    assert check(write_tree(tmp_path / "fixed", fixed)) == []


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith("usage: dg")


def test_help_loads_no_runtime_dependency() -> None:
    help_run = (
        "import contextlib, io\n"
        "from delegate.cli import main\n"
        "with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):\n"
        "    main(['--help'])"
    )
    assert heavy_loaded("import psutil") == {"psutil"}
    assert heavy_loaded(help_run) == set()


def test_project_has_no_generic_leaks() -> None:
    assert generic_violations(PROJECT) == []


def test_project_has_no_private_leaks() -> None:
    patterns_file = os.environ.get("DG_PRIVATE_PATTERNS")
    if not patterns_file:
        pytest.skip("DG_PRIVATE_PATTERNS is not set")
    assert private_violations(PROJECT, load_patterns(Path(patterns_file))) == []


def test_generic_scan_reports_planted_leaks_without_their_values(tmp_path: Path) -> None:
    internal_id = "/".join(("internal", "model-x"))
    bad = {
        "examples/config.toml": 'upstream = "https://llm.acme-corp.dev/v1"\n',
        "tests/fixtures/x/run.jsonl": f'{{"model": "{internal_id}"}}\n',
        "delegate/routes/x.py": 'api_key = "sk-abcdefghijklmnopqrstuvwx"\n',
        "README.md": 'token: "q8Zr2LmP0vXy7"\n',
    }
    fixed = {
        "examples/config.toml": 'upstream = "https://llm.example.com/v1"\n',
        "tests/fixtures/x/run.jsonl": '{"base_url": "http://localhost:8080", "model": "opus"}\n',
        "delegate/routes/x.py": 'key_env = "EXAMPLE_API_KEY"\napi_key = "$EXAMPLE_API_KEY"\n',
        "README.md": 'token: "EXAMPLE_TOKEN"\n',
        "uv.lock": 'source = { registry = "https://pypi.org/simple" }\n',
    }
    assert generic_violations(write_tree(tmp_path / "bad", bad)) == [
        "README.md:1: credential-looking value",
        "delegate/routes/x.py:1: credential-looking value",
        "examples/config.toml:1: URL to a non-example host",
        "tests/fixtures/x/run.jsonl:1: internal model id",
    ]
    assert generic_violations(write_tree(tmp_path / "fixed", fixed)) == []


def test_private_scan_reports_planted_leaks(tmp_path: Path) -> None:
    patterns = write_tree(tmp_path, {"patterns.txt": "# hosts\n\nacme-secret-host\n"})
    root = tmp_path / "project"
    write_tree(root, {"uv.lock": "url = acme-secret-host\n", "README.md": "generic\n"})
    assert private_violations(root, load_patterns(patterns / "patterns.txt")) == [
        "uv.lock:1: private pattern on line 3"
    ]
    (root / "uv.lock").write_text("url = example.com\n")
    assert private_violations(root, load_patterns(patterns / "patterns.txt")) == []
