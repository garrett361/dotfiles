# delegate (`dg`)

`dg` lets one coding agent, the orchestrator, hand work to other agent programs and models, the workers: start them, steer them, answer their questions, collect their results, and stop them all when the orchestrator exits. It re-implements T3 Code's delegation model as a small Python package. This folder is self-contained: nothing in it reads or imports anything else in the repo it lives in, so `git subtree split --prefix=delegate` can lift it out later.

## The one check

Run it from `delegate/` before every commit, and whenever a change might have broken something. It finishes in seconds.

```sh
uv run ruff format --check . && uv run ruff check . && uv run ty check delegate && uv run pytest -q -m "not live"
```

To also check for your own private strings (hosts, key variable names, model ids), point `DG_PRIVATE_PATTERNS` at a file of Python regexes, one per line (blank lines and lines starting with `#` are skipped). Keep that file outside the repo.

```sh
DG_PRIVATE_PATTERNS=~/path/to/patterns.txt uv run pytest -q -m "not live" tests/test_structure.py
```

## Module ranks

A module imports only from a strictly lower rank. `tests/test_structure.py` holds the same table as `RANK` and fails on any back-edge or same-rank edge, counting imports inside functions and under `if TYPE_CHECKING:`. A new module fails until it has a rank there and here.

- **L0** `types`
- **L1** `config`, `modes`, `usage`, `prompts.keys`
- **L2** `model`, `prompts.render`, `routes.base`
- **L3** `harnesses.base`, `machine`, `store`
- **L4** `control`, `env`, `owner`, `harnesses.acp`, `harnesses.claude`, `harnesses.codex`, `harnesses.fake`, `routes.native`, `routes.gemini_translator`
- **L5** `delegate`, `supervisor`, `harnesses.agy`, `harnesses.prime_agent`
- **L6** `mcp_server`, `registry`
- **L7** `cli`
- **L8** `__main__`

Since `types` sits at L0, a record another L0 vocabulary type needs (such as the per-turn `Usage` on `TurnEnded`) lives in `types`; `usage` holds pricing and totals.

## Structure rules

`tests/test_structure.py` checks each of these by parsing the source with `ast`, and plants a violation of each in a temporary tree to prove the check fires.

- The core never names a harness. Only `cli` imports `registry`, the composition root. Only `registry` and modules in the same subpackage import a specific harness (`harnesses/<name>.py`) or route (`routes/<name>.py`); everything else uses `harnesses/base.py` and `routes/base.py`.
- `__init__.py` files hold no code, so importing a submodule loads nothing else.
- No harness name (claude, codex, agy, antigravity, prime-agent) in a string literal outside `harnesses/` and `prompts/`.
- No prose-like string literal (three or more words) outside `prompts/`, including in harness modules, which hold protocol mechanics only. Docstrings are exempt. Log lines use `key=value` fields.
- Every dataclass is `@dataclass(frozen=True, kw_only=True, slots=True)`.
- Every `match` ends in `case _: assert_never(x)`, so ty fails when a new event, status or key goes unhandled.
- `dg --help` loads no runtime dependency (`acp`, `claude_agent_sdk`, `jsonschema`, `mcp`, `psutil`, `pydantic`): import them inside the function that needs them.

ty runs with warnings as errors and requires `@override` on every override. Python 3.11 has no `typing.override`, so import it from `typing_extensions`.

## Where model-facing text lives

Everything a model or an agent reads (the line that introduces a brief, delivered results, questions, error messages and their next commands, help text, MCP tool descriptions) lives in `delegate/prompts/` as templates, base wording in `prompts/base/` and per-harness overrides in `prompts/<harness>/`, plus the skill in `skills/`. Code produces typed values and `prompts/render.py` turns them into text. Base wording follows T3 Code's, with dg's command names.

## Generic only, no secrets

The repo is public. Nothing specific to a person or employer goes in this folder: no endpoint hosts, key variable names, team headers, internal model ids or prices. Those live in the user's own config (`~/.config/delegate/config.toml`) and live tests read them from there or from the environment, skipping when absent. Examples use `example.com` hosts and `EXAMPLE_` variable names. The generic-only test fails on URLs to hosts other than example hosts and localhost, on `internal/` model ids and on credential-looking values, in every file here except `uv.lock` and `tests/test_structure.py` (which holds the planted samples); private patterns cover those two as well.

Configs name environment variables and never hold a secret's value. Never print, log, record or put on a command line the value of a key or token.

## Testing

- Tests assert behavior: outputs, state changes, exceptions, side effects.
- `@pytest.mark.live` marks tests that drive a real harness (its binary, login and network); the check above skips them. `@pytest.mark.perf` marks timing and memory measurements; run them with `-m perf`.
- Markers are strict, and so is xfail: a known bug is a test marked `@pytest.mark.xfail(strict=True, reason=...)`, whose reason is a work item someone with no context can pick up. When the bug is fixed the test passes, the suite fails, and the marker comes off in the same commit. `uv run pytest -q -rx` lists them.

## Conventions

- Python 3.11+, flat layout (`delegate/delegate/`), console script `dg = delegate.cli:main`.
- ruff (line length 100) and ty, configured in `pyproject.toml`.
- No comments. A docstring, where one helps, is one sentence. No em or en dashes in any file.
- Commits that touch `delegate/` touch nothing else and use the `delegate` scope: `feat(delegate): add the thread state machine`.
