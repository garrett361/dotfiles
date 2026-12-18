"""Structure rules for the package, checked by parsing its source, plus the generic-only scan."""

import ast
import io
import json
import os
import re
import subprocess
import sys
import tokenize
from collections.abc import Callable, Iterator, Mapping
from dataclasses import fields
from pathlib import Path

import pytest

from delegate.cli import main
from delegate.config import CREDENTIAL, Config, Limits, RouteConfig, Target

PROJECT = Path(__file__).resolve().parents[1]
PACKAGE = PROJECT / "delegate"
TOP = "delegate"

RANK = {
    "types": 0,
    "config": 1,
    "modes": 1,
    "usage": 1,
    "stats": 1,
    "prompts.keys": 1,
    "model": 2,
    "routes.base": 2,
    "routes.pricing": 3,
    "harnesses.base": 3,
    "harnesses.codex_protocol": 3,
    "prompts.render": 3,
    "machine": 3,
    "store": 3,
    "skills": 4,
    "metrics": 4,
    "control": 4,
    "env": 4,
    "owner": 4,
    "procs": 4,
    "harnesses.acp": 4,
    "harnesses.claude": 4,
    "harnesses.codex": 4,
    "harnesses.fake": 4,
    "routes.native": 4,
    "routes.gemini_translator": 4,
    "tasks": 5,
    "targets": 6,
    "listing": 6,
    "waiting": 7,
    "delegate": 7,
    "output": 4,
    "doctor": 9,
    "supervisor": 5,
    "harnesses.agy": 5,
    "harnesses.prime_agent": 5,
    "registry": 8,
    "cli": 10,
    "__main__": 11,
}

EXTENSION_PACKAGES = ("harnesses", "routes")
EXTENSION_IMPORTS = frozenset(
    {"types", "config", "usage", "model", "harnesses.base", "routes.base"}
)
MACHINE_IMPORTS = frozenset({"types", "config", "model", "usage", "modes"})
MACHINE_STDLIB = frozenset(
    {"dataclasses", "typing", "typing_extensions", "collections.abc", "enum"}
)
STATUS_OWNERS = frozenset({"Task", "ThreadState", "replace"})
STATUS_FIELDS = frozenset({"status", "phase"})
UNSCOPED_TASKS = frozenset({"create_task", "ensure_future"})
MUTABLE = frozenset({"list", "dict", "set", "List", "Dict", "Set"})
NOT_EXHAUSTIVE = "match does not end in case _: assert_never(subject)"
HEAVY = frozenset({"acp", "asyncio", "claude_agent_sdk", "jsonschema", "psutil", "pydantic"})
GIT_TIMEOUT_S = 30.0

HARNESS_NAME = re.compile(
    r"(?<![a-z0-9])(claude|codex|agy|antigravity|prime[-_]agent)(?![a-z0-9])", re.IGNORECASE
)
WORD = re.compile(r"[A-Za-z][a-z]*[,.;:!?]?")
PROSE_MIN_WORDS = 3

PUBLIC_UPSTREAM_URLS = (
    "https://github.com/pingdotgg/t3code",
    "https://github.com/garrett361/dotfiles#subdirectory=delegate",
)

GENERIC: dict[str, re.Pattern[str]] = {
    "URL to a non-example host": re.compile(
        r"\b[a-z][a-z0-9+.-]*://(?!(localhost|127\.0\.0\.1|([\w-]+\.)*example\.com"
        r"|pypi\.org|files\.pythonhosted\.org)(?![\w.-]))",
        re.IGNORECASE,
    ),
    "internal model id": re.compile(r"\binternal/[A-Za-z0-9]"),
    "credential-looking value": re.compile(
        CREDENTIAL.pattern
        + r"|(?<![A-Za-z0-9])(?i:api[_-]?key|secret|token|password)\b[\"']?\s*[:=]\s*[\"']"
        r"(?![A-Z][A-Z0-9_]*[\"'])(?!\$)[^\"'\s]{8,}[\"']"
    ),
}
ARCHIVE_SKIP = frozenset({".venv", ".pytest_cache", ".ruff_cache", "__pycache__", "build", "dist"})
GENERIC_SKIP = frozenset({"tests/test_structure.py"})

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
        src_package = src.partition(".")[0]
        if (
            src_package in EXTENSION_PACKAGES
            and dst not in EXTENSION_IMPORTS
            and package != src_package
        ):
            out.append(f"{src} imports {dst}; {src_package}/ may not")
    return out


def external_imports(tree: ast.Module) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            yield node.lineno, node.module


def machine_violations(root: Path) -> list[str]:
    path = root / "machine.py"
    if not path.exists():
        return []
    tree = ast.parse(path.read_text())
    out = [
        f"machine.py imports {dst}; it may import only {sorted(MACHINE_IMPORTS)}"
        for dst in sorted(imports("machine", tree, set(modules(root))) - MACHINE_IMPORTS)
    ]
    out += [
        f"machine.py:{line}: imports {name}"
        for line, name in external_imports(tree)
        if name.partition(".")[0] != TOP and name not in MACHINE_STDLIB
    ]
    out += [
        f"machine.py:{node.lineno}: async code"
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef | ast.Await | ast.AsyncFor | ast.AsyncWith)
    ]
    return out


def call_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else None


def names_task_group(annotation: ast.expr | None) -> bool:
    return annotation is not None and any(
        is_named(part, "TaskGroup") for part in ast.walk(annotation) if isinstance(part, ast.expr)
    )


def task_groups(tree: ast.Module) -> set[str]:
    """Names and attributes this module binds to a TaskGroup."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.withitem)
            and isinstance(node.context_expr, ast.Call)
            and is_named(node.context_expr.func, "TaskGroup")
            and isinstance(node.optional_vars, ast.Name)
        ):
            found.add(node.optional_vars.id)
        elif isinstance(node, ast.arg) and names_task_group(node.annotation):
            found.add(node.arg)
        elif isinstance(node, ast.AnnAssign) and names_task_group(node.annotation):
            target = node.target
            found.add(target.id if isinstance(target, ast.Name) else getattr(target, "attr", ""))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and is_named(node.value, *found):
            found |= {t.attr for t in node.targets if isinstance(t, ast.Attribute)}
    return found


def receiver(call: ast.Call) -> str | None:
    if not isinstance(call.func, ast.Attribute):
        return None
    value = call.func.value
    if isinstance(value, ast.Name):
        return value.id
    return value.attr if isinstance(value, ast.Attribute) else None


def is_unscoped_task(node: ast.AST, groups: set[str]) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "ensure_future":
            return True
        return node.func.attr == "create_task" and receiver(node) not in groups
    return (
        isinstance(node, ast.ImportFrom)
        and node.module == "asyncio"
        and any(alias.name in UNSCOPED_TASKS for alias in node.names)
    )


def call_violations(root: Path) -> list[str]:
    out = []
    for rel, tree in sources(root):
        groups = task_groups(tree)
        for node in ast.walk(tree):
            if (
                rel != "machine.py"
                and isinstance(node, ast.Call)
                and call_name(node) in STATUS_OWNERS
                and any(k.arg in STATUS_FIELDS or k.arg is None for k in node.keywords)
            ):
                out.append(f"{rel}:{node.lineno}: status or phase set outside machine.py")
            if is_unscoped_task(node, groups):
                out.append(f"{rel}:{getattr(node, 'lineno', 0)}: unscoped task; use TaskGroup")
            if (
                rel != "registry.py"
                and isinstance(node, ast.Call)
                and is_named(node.func, "__import__")
            ):
                out.append(f"{rel}:{node.lineno}: imports by name; only registry may")
        if rel != "registry.py":
            out += [
                f"{rel}:{line}: imports importlib; only registry may"
                for line, name in external_imports(tree)
                if name.partition(".")[0] == "importlib"
            ]
    return out


def comment_violations(root: Path) -> list[str]:
    return [
        f"{path.relative_to(root).as_posix()}:{token.start[0]}: comment"
        for path in sorted(root.rglob("*.py"))
        for token in tokenize.generate_tokens(io.StringIO(path.read_text()).readline)
        if token.type == tokenize.COMMENT
    ]


def init_violations(root: Path) -> list[str]:
    return [
        f"{path.relative_to(root).as_posix()}: not empty"
        for path in sorted(root.rglob("__init__.py"))
        if path.read_text().strip()
    ]


def docstrings(tree: ast.Module) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                found.add(id(first.value))
    return found


def regex_sources(tree: ast.Module) -> set[int]:
    return {
        id(node.args[0])
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and is_named(node.func.value, "re")
        and node.func.attr == "compile"
        and node.args
    }


def string_literals(tree: ast.Module) -> Iterator[tuple[int, str, bool]]:
    """Each non-docstring literal's line and text, and whether it goes straight to re.compile."""
    skip = docstrings(tree)
    regexes = regex_sources(tree)
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.JoinedStr):
            skip.update(id(part) for part in node.values if isinstance(part, ast.Constant))
            parts = [v.value if isinstance(v, ast.Constant) else " {} " for v in node.values]
            yield node.lineno, "".join(str(part) for part in parts), id(node) in regexes
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value, id(node) in regexes


def is_prose(text: str) -> bool:
    return sum(bool(WORD.fullmatch(token)) for token in text.split()) >= PROSE_MIN_WORDS


def docstring_violations(tree: ast.Module) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        if (isinstance(node, ast.Name) and node.id == "__doc__") or (
            isinstance(node, ast.Attribute) and node.attr == "__doc__"
        ):
            yield node.lineno, "__doc__ reaches a model"


def string_violations(root: Path) -> list[str]:
    out = []
    for rel, tree in sources(root):
        top = rel.split("/")[0]
        if top == "prompts":
            continue
        for line, text, regex in string_literals(tree):
            if top != "harnesses" and HARNESS_NAME.search(text):
                out.append(f"{rel}:{line}: harness name in {text[:60]!r}")
            if is_prose(text) and not (regex and top == "harnesses"):
                out.append(f"{rel}:{line}: prose-like literal {text[:60]!r}")
        out += [f"{rel}:{line}: {problem}" for line, problem in docstring_violations(tree)]
    return out


def is_named(node: ast.expr, *names: str) -> bool:
    return (isinstance(node, ast.Name) and node.id in names) or (
        isinstance(node, ast.Attribute) and node.attr in names
    )


def is_strict_dataclass(decorator: ast.expr) -> bool:
    if not isinstance(decorator, ast.Call):
        return False
    flags = {k.arg: k.value for k in decorator.keywords}
    return all(
        isinstance(value := flags.get(flag), ast.Constant) and value.value is True
        for flag in ("frozen", "kw_only", "slots")
    )


def annotation_parts(annotation: ast.expr) -> Iterator[ast.AST]:
    """Every node of an annotation, parsing string annotations as the code they quote."""
    for part in ast.walk(annotation):
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            yield from annotation_parts(ast.parse(part.value, mode="eval").body)
        else:
            yield part


def mutable_fields(node: ast.ClassDef) -> list[str]:
    return [
        field.target.id
        for field in node.body
        if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)
        if any(
            isinstance(part, ast.Name) and part.id in MUTABLE
            for part in annotation_parts(field.annotation)
        )
    ]


def dataclass_violations(root: Path) -> list[str]:
    out = []
    for rel, tree in sources(root):
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            is_record = False
            for decorator in node.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                if is_named(target, "dataclass"):
                    is_record = True
                    if not is_strict_dataclass(decorator):
                        out.append(
                            f"{rel}:{node.lineno}: {node.name} is not frozen, kw_only, slots"
                        )
            if is_record:
                out += [
                    f"{rel}:{node.lineno}: {node.name}.{name} is mutable"
                    for name in mutable_fields(node)
                ]
            if any(is_named(base, "BaseModel") for base in node.bases):
                out.append(f"{rel}:{node.lineno}: {node.name} is a BaseModel; use a dataclass")
    return out


def ends_in_assert_never(match: ast.Match) -> bool:
    last = match.cases[-1]
    pattern = last.pattern
    if not isinstance(pattern, ast.MatchAs) or pattern.pattern or pattern.name or last.guard:
        return False
    only = last.body[0] if len(last.body) == 1 else None
    if not (isinstance(only, ast.Expr) and isinstance(only.value, ast.Call)):
        return False
    call = only.value
    return (
        is_named(call.func, "assert_never")
        and len(call.args) == 1
        and ast.dump(call.args[0]) == ast.dump(match.subject)
    )


def match_violations(root: Path) -> list[str]:
    return [
        f"{rel}:{node.lineno}: {NOT_EXHAUSTIVE}"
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
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard", "-z"],
            capture_output=True,
            text=True,
            cwd=root,
            timeout=GIT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        listed = None
    if listed is not None and listed.returncode == 0:
        rels = sorted(rel for rel in listed.stdout.split("\0") if rel)
    else:
        rels = []
        for folder, directories, files in os.walk(root):
            directories[:] = [
                name
                for name in directories
                if name not in ARCHIVE_SKIP and not name.endswith(".egg-info")
            ]
            rels.extend((Path(folder) / name).relative_to(root).as_posix() for name in files)
        rels.sort()
    for rel in rels:
        path = root / rel
        if path.is_file():
            yield rel, path.read_text(errors="replace")


def leaks(
    root: Path, patterns: Mapping[str, re.Pattern[str]], skip: frozenset[str] = frozenset()
) -> list[str]:
    return [
        f"{rel}:{number}: {label}"
        for rel, text in project_files(root)
        if rel not in skip
        for number, line in enumerate([rel, *text.splitlines()])
        for label, pattern in patterns.items()
        if pattern.search(line)
    ]


def generic_patterns() -> dict[str, re.Pattern[str]]:
    upstreams = "|".join(re.escape(url) for url in PUBLIC_UPSTREAM_URLS)
    url_pattern = GENERIC["URL to a non-example host"]
    return {
        **GENERIC,
        "URL to a non-example host": re.compile(
            rf"(?!(?:git\+)?(?:{upstreams})(?=$|[\s<>()\[\]`\"']))" + url_pattern.pattern,
            url_pattern.flags,
        ),
        "home path": re.compile(re.escape(str(Path.home()))),
    }


def load_patterns(path: Path) -> dict[str, re.Pattern[str]]:
    return {
        f"private pattern on line {number}": re.compile(line)
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if line.strip() and not line.startswith("#")
    }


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
    "machine": machine_violations,
    "calls": call_violations,
    "comments": comment_violations,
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
        {"harnesses/__init__.py": ""},
        ["harnesses/__init__.py: not empty"],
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
    "prose inside an f-string field": (
        string_violations,
        {"store.py": "def f(t):\n    return f\"{t or 'no result was found'}\"\n"},
        {"store.py": "def f(t):\n    return f\"{t or 'none'}\"\n"},
        ["store.py:2: prose-like literal 'no result was found'"],
    ),
    "prose kept out of a regex": (
        string_violations,
        {"harnesses/codex.py": 'TEXT = "turn was interrupted"\nPATTERN = re.compile(TEXT)\n'},
        {"harnesses/codex.py": 'PATTERN = re.compile("turn was interrupted")\n'},
        ["harnesses/codex.py:1: prose-like literal 'turn was interrupted'"],
    ),
    "help text from a docstring": (
        string_violations,
        {"cli.py": "def build():\n    return ArgumentParser(description=__doc__)\n"},
        {"cli.py": "def build(help_text):\n    return ArgumentParser(description=help_text)\n"},
        ["cli.py:2: __doc__ reaches a model"],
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
        [f"machine.py:1: {NOT_EXHAUSTIVE}"],
    ),
    "guarded wildcard": (
        match_violations,
        {"machine.py": "match x:\n    case _ if y:\n        assert_never(x)\n"},
        {"machine.py": EXHAUSTIVE},
        [f"machine.py:1: {NOT_EXHAUSTIVE}"],
    ),
    "assert_never on part of the subject": (
        match_violations,
        {"machine.py": "match a, b:\n    case _:\n        assert_never(b)\n"},
        {"machine.py": "match a, b:\n    case _:\n        assert_never((a, b))\n"},
        [f"machine.py:1: {NOT_EXHAUSTIVE}"],
    ),
    "impure machine": (
        machine_violations,
        {
            "store.py": "",
            "machine.py": "import time\nfrom delegate import store\nasync def f():\n    pass\n",
        },
        {"machine.py": "from dataclasses import replace\nfrom delegate import model\n"},
        [
            "machine.py imports store; it may import only "
            "['config', 'model', 'modes', 'types', 'usage']",
            "machine.py:1: imports time",
            "machine.py:3: async code",
        ],
    ),
    "status set outside machine": (
        call_violations,
        {"store.py": 'def f(task):\n    return replace(task, status="failed")\n'},
        {
            "store.py": 'def f():\n    return Usage(status="complete")\n',
            "machine.py": 'def f(task):\n    return replace(task, status="failed")\n',
        },
        ["store.py:2: status or phase set outside machine.py"],
    ),
    "unscoped asyncio task": (
        call_violations,
        {"supervisor.py": "async def f(c):\n    asyncio.create_task(c)\n"},
        {"supervisor.py": "async def f(c, tg: asyncio.TaskGroup):\n    tg.create_task(c)\n"},
        ["supervisor.py:2: unscoped task; use TaskGroup"],
    ),
    "importlib outside registry": (
        call_violations,
        {"delegate.py": "import importlib\n"},
        {"registry.py": "import importlib\n"},
        ["delegate.py:1: imports importlib; only registry may"],
    ),
    "comment in the package": (
        comment_violations,
        {"store.py": "x = 1  # noqa: E501\n"},
        {"store.py": 'x = "# not a comment"\n'},
        ["store.py:1: comment"],
    ),
    "harness module imports the store": (
        wiring_violations,
        {"store.py": "", "harnesses/codex.py": "from delegate import store\n"},
        {
            "harnesses/base.py": "",
            "routes/base.py": "",
            "harnesses/codex.py": "from delegate import types\nfrom . import base\n",
            "routes/native.py": "from delegate.harnesses import base\n",
        },
        ["harnesses.codex imports store; harnesses/ may not"],
    ),
    "import by name outside registry": (
        call_violations,
        {"supervisor.py": "def f(n):\n    return __import__(n)\n"},
        {"registry.py": "def f(n):\n    return __import__(n)\n"},
        ["supervisor.py:2: imports by name; only registry may"],
    ),
    "harness name in a core regex": (
        string_violations,
        {"owner.py": 'PATTERN = re.compile("claude|codex")\n'},
        {"harnesses/claude.py": 'PATTERN = re.compile("claude|codex")\n'},
        ["owner.py:1: harness name in 'claude|codex'"],
    ),
    "prose in a core regex": (
        string_violations,
        {"store.py": 'PATTERN = re.compile("turn was interrupted")\n'},
        {"harnesses/codex.py": 'PATTERN = re.compile("turn was interrupted")\n'},
        ["store.py:1: prose-like literal 'turn was interrupted'"],
    ),
    "status set through a splat": (
        call_violations,
        {"store.py": 'def f(t):\n    return replace(t, **{"status": "failed"})\n'},
        {"machine.py": 'def f(t):\n    return replace(t, **{"status": "failed"})\n'},
        ["store.py:2: status or phase set outside machine.py"],
    ),
    "task created on a loop": (
        call_violations,
        {"supervisor.py": "async def f(loop, c):\n    loop.create_task(c)\n"},
        {
            "supervisor.py": "async def f(c):\n"
            "    async with asyncio.TaskGroup() as tg:\n"
            "        tg.create_task(c)\n"
            "class S:\n"
            "    def __init__(self, group: asyncio.TaskGroup) -> None:\n"
            "        self.group = group\n"
            "    def go(self, c):\n"
            "        self.group.create_task(c)\n"
        },
        ["supervisor.py:2: unscoped task; use TaskGroup"],
    ),
    "typing List field": (
        dataclass_violations,
        {"model.py": STRICT.replace("x: int", "x: List[str]")},
        {"model.py": STRICT.replace("x: int", "x: tuple[str, ...]")},
        ["model.py:2: A.x is mutable"],
    ),
    "quoted mutable field": (
        dataclass_violations,
        {"model.py": STRICT.replace("x: int", 'x: "dict[str, int]"')},
        {"model.py": STRICT.replace("x: int", 'x: "Mapping[str, int]"')},
        ["model.py:2: A.x is mutable"],
    ),
    "mutable record field": (
        dataclass_violations,
        {"model.py": STRICT.replace("x: int", "x: tuple[list[str], ...]")},
        {"model.py": STRICT.replace("x: int", "x: Mapping[str, tuple[str, ...]]")},
        ["model.py:2: A.x is mutable"],
    ),
    "pydantic model": (
        dataclass_violations,
        {"config.py": "class M(BaseModel):\n    x: int\n"},
        {"config.py": STRICT},
        ["config.py:1: M is a BaseModel; use a dataclass"],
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
    assert "usage: dg" in capsys.readouterr().out


@pytest.mark.parametrize("args", [[], ["--help"], ["start", "--help"], ["--help", "--verbose"]])
def test_help_loads_no_runtime_dependency(args: list[str]) -> None:
    help_run = (
        "import contextlib, io\n"
        "from delegate.cli import main\n"
        "with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(SystemExit):\n"
        f"    main({args!r})"
    )
    assert heavy_loaded("import psutil") == {"psutil"}
    assert heavy_loaded(help_run) == set()


def test_project_has_no_generic_leaks() -> None:
    assert leaks(PROJECT, generic_patterns(), GENERIC_SKIP) == []


def test_project_has_no_private_leaks() -> None:
    patterns_file = os.environ.get("DG_PRIVATE_PATTERNS")
    if not patterns_file:
        pytest.skip("DG_PRIVATE_PATTERNS is not set")
    assert leaks(PROJECT, load_patterns(Path(patterns_file))) == []


def test_generic_scan_reports_planted_leaks_without_their_values(tmp_path: Path) -> None:
    internal_id = "/".join(("internal", "model-x"))
    bad = {
        "examples/config.toml": 'upstream = "https://llm.acme-corp.dev/v1"\n',
        "tests/fixtures/x/run.jsonl": f'{{"model": "{internal_id}"}}\n',
        "delegate/routes/x.py": 'api_key = "sk-abcdefghijklmnopqrstuvwx"\n',
        "README.md": 'token: "q8Zr2LmP0vXy7"\nMY_API_KEY = "q8Zr2LmP0vXy7"\n',
        "tests/test_x.py": f'CWD = "{Path.home()}/work"\nURL = "WSS://relay.acme-corp.dev"\n',
        "uv.lock": 'source = { registry = "https://pypi.acme-corp.dev/simple" }\n',
        f".hidden/{internal_id}.txt": "plain\n",
    }
    fixed = {
        "examples/config.toml": 'upstream = "https://llm.example.com/v1"\n',
        "tests/fixtures/x/run.jsonl": '{"base_url": "http://localhost:8080", "model": "opus"}\n',
        "delegate/routes/x.py": 'api_key_env = "EXAMPLE_API_KEY"\napi_key = "$EXAMPLE_API_KEY"\n',
        "README.md": 'token: "EXAMPLE_TOKEN"\n',
        "tests/test_x.py": 'CWD = "~/work"\nURL = "wss://relay.example.com"\n',
        "uv.lock": 'source = { registry = "https://pypi.org/simple" }\n',
    }
    assert leaks(write_tree(tmp_path / "bad", bad), generic_patterns(), GENERIC_SKIP) == [
        f".hidden/{internal_id}.txt:0: internal model id",
        "README.md:1: credential-looking value",
        "README.md:2: credential-looking value",
        "delegate/routes/x.py:1: credential-looking value",
        "examples/config.toml:1: URL to a non-example host",
        "tests/fixtures/x/run.jsonl:1: internal model id",
        "tests/test_x.py:1: home path",
        "tests/test_x.py:2: URL to a non-example host",
        "uv.lock:1: URL to a non-example host",
    ]
    assert leaks(write_tree(tmp_path / "fixed", fixed), generic_patterns(), GENERIC_SKIP) == []


def test_private_scan_reports_planted_leaks(tmp_path: Path) -> None:
    patterns = write_tree(tmp_path, {"patterns.txt": "# hosts\n\nacme-secret-host\n"})
    root = tmp_path / "project"
    write_tree(root, {"uv.lock": "url = acme-secret-host\n", "README.md": "generic\n"})
    assert leaks(root, load_patterns(patterns / "patterns.txt")) == [
        "uv.lock:1: private pattern on line 3"
    ]
    (root / "uv.lock").write_text("url = example.com\n")
    assert leaks(root, load_patterns(patterns / "patterns.txt")) == []


@pytest.mark.parametrize(
    "folder",
    [".venv", ".pytest_cache", ".ruff_cache", "__pycache__", "build", "dist", "pkg.egg-info"],
)
def test_archive_leak_scans_skip_generated_directories(tmp_path: Path, folder: str) -> None:
    root = write_tree(
        tmp_path,
        {
            f"{folder}/cached.txt": "https://private.invalid/token\narchive-canary\n",
            "delegate/source.py": "archive-canary\n",
        },
    )
    assert leaks(root, generic_patterns(), GENERIC_SKIP) == []
    assert leaks(root, {"private": re.compile("archive-canary")}) == [
        "delegate/source.py:1: private"
    ]


def test_a_hung_git_falls_back_to_walking_the_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "git").write_text("#!/bin/sh\nsleep 5\n")
    (tools / "git").chmod(0o700)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(sys.modules[__name__], "GIT_TIMEOUT_S", 0.5)
    root = write_tree(tmp_path / "root", {"delegate/source.py": "archive-canary\n"})
    assert [rel for rel, _ in project_files(root)] == ["delegate/source.py"]


def test_git_tracked_cache_files_are_still_scanned(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, timeout=GIT_TIMEOUT_S)
    write_tree(tmp_path, {".venv/tracked.txt": "archive-canary\n"})
    subprocess.run(
        ["git", "add", "-f", ".venv/tracked.txt"], cwd=tmp_path, check=True, timeout=GIT_TIMEOUT_S
    )
    assert leaks(tmp_path, {"private": re.compile("archive-canary")}) == [
        ".venv/tracked.txt:1: private"
    ]


def test_generic_url_allowlist_is_exact_and_preserves_other_scans(tmp_path: Path) -> None:
    upstream = "https://github.com/pingdotgg/t3code"
    root = write_tree(tmp_path, {"README.md": f"[T3 Code]({upstream})\n"})
    assert leaks(root, generic_patterns()) == []
    assert leaks(root, {"private": re.compile("pingdotgg")}) == ["README.md:1: private"]
    for url in (
        upstream + "/private",
        upstream + "?token=value",
        upstream + ".evil",
        "https://github.com/other/repo",
        upstream.replace("github.com", "github.com.evil"),
    ):
        (root / "README.md").write_text(f"[link]({url})\n")
        assert leaks(root, generic_patterns()) == ["README.md:1: URL to a non-example host"]
    (root / "README.md").write_text(f"{upstream} https://private.invalid\n")
    assert leaks(root, generic_patterns()) == ["README.md:1: URL to a non-example host"]


def test_configuration_reference_matches_settings() -> None:
    doc = PROJECT / "docs/configuration.md"
    expected = {
        (section, field.name): field.default
        for section, record, excluded in (
            ("Top level", Config, {"targets", "routes", "limits", "unavailable", "variables"}),
            ("[targets.NAME]", Target, {"name"}),
            ("[routes.NAME]", RouteConfig, {"name"}),
            ("[limits]", Limits, set()),
        )
        for field in fields(record)
        if field.name not in excluded
    }
    section = ""
    documented = set()
    fixes = []
    for line in doc.read_text().splitlines():
        if line.startswith("## "):
            section = line[3:].strip("`")
        if line.startswith("| `"):
            _, name, _, cell, _ = line.split("|", 4)
            key = name.strip(" `")
            documented.add((section, key))
            default = expected.get((section, key))
            if (
                isinstance(default, (str, int, float))
                and default != ""
                and cell.strip(" `") != str(default)
            ):
                fixes.append(f"Set `{key}` under {section} to default `{default}` in {doc}")
    for action, settings in (
        ("Add", expected.keys() - documented),
        ("Remove", documented - expected.keys()),
    ):
        for section, key in sorted(settings):
            fixes.append(f"{action} the `{key}` row under {section} in {doc}")
    assert not fixes, "\n".join(fixes)
