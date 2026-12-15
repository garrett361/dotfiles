# delegate (`dg`)

`dg` lets one coding agent, the orchestrator, hand work to other agent programs and models, the workers: start them, steer them, answer their questions, collect their results, and stop them all when the orchestrator exits. It re-implements T3 Code's delegation model. Nothing in this folder reads or imports anything outside it, so `git subtree split --prefix=delegate` can lift it out later.

## The one check

Run it from `delegate/` before every commit and whenever a change might have broken something:

```sh
uv run ruff format --check . && uv run ruff check . && uv run ty check delegate && uv run pytest -q -m "not live and not perf" -n auto
```

To also scan for your own private strings, set `DG_PRIVATE_PATTERNS` to a file of Python regexes, one per line (`#` lines skipped), kept outside the repo.

## Structure

`tests/test_structure.py` enforces these by parsing the source:

- A module imports only from a strictly lower rank in that file's `RANK` table, counting imports inside functions and under `if TYPE_CHECKING:`. A new module needs a rank there.
- Only `cli` imports `registry`, the composition root. Only `registry` and modules in the same subpackage import a specific harness (`harnesses/<name>.py`) or route (`routes/<name>.py`); everything else uses `harnesses/base.py` and `routes/base.py`.
- `__init__.py` files are empty.
- No harness name in a string literal outside `harnesses/` and `prompts/`, and no prose-like literal (three or more words) outside `prompts/`. Docstrings are exempt unless they reach a model (`__doc__`, or a function decorated with an MCP `tool`, `prompt` or `resource`). In `harnesses/` only, a literal passed directly to `re.compile` is exempt from the prose rule, for recognizing harness output. Log lines use `key=value` fields.
- Every record is a `@dataclass(frozen=True, kw_only=True, slots=True)` with no `list`, `dict` or `set` field; pydantic validates records at the file boundary through `TypeAdapter`, with `__pydantic_config__ = FORBID`, and no class subclasses `BaseModel`. MCP tool results in `mcp_server.py` are `TypedDict`s instead: the MCP SDK derives a tool's output schema from them, and it cannot read a slots dataclass.
- Every `match` ends in `case _: assert_never(subject)`, passing exactly the match subject; for a tuple subject, pass the whole tuple: `assert_never((state.phase, item))`. Since `assert_never` needs a closed set, parse open protocol input into closed types (pydantic) before any `match`.
- `dg --help` loads no runtime dependency: import them inside the function that needs them.

ty treats warnings as errors and requires `@override`; on Python 3.11 import it from `typing_extensions`.

## Model-facing text

Everything a model or agent reads (the line that introduces a brief, delivered results, questions, error messages and their next commands, help text, MCP tool descriptions) is a template in `delegate/prompts/`: base wording in `prompts/base/`, per-harness overrides in `prompts/<harness>/`. Code produces typed values and `prompts/render.py` turns them into text. Base wording follows T3 Code's, with dg's command names.

## Generic only, no secrets

The repo is public. No endpoint hosts, key variable names, team headers, internal model ids or prices: those come from the user's environment. The user's `config.toml` (in `~/.config/delegate/` by default) may itself be checked in and symlinked, so it holds no private values either: every string value and table key in it may be a `$NAME` or `${NAME}` reference, expanded only in memory, and `key_env` values must expand to a variable name. An unset variable makes only the target, route or harness entry that uses it unavailable (and targets and harness entries on that route); anywhere else it refuses the config. Live tests read private values from the environment and skip when absent. Examples use `example.com` hosts and `EXAMPLE_` variable names. Configs name environment variables, never values; never print, log, record or put on a command line the value of a key or token.

## Tests

- Tests assert behavior: outputs, state changes, exceptions, side effects.
- `@pytest.mark.live` tests drive a real harness and the check skips them; `@pytest.mark.perf` tests measure time and memory (`-m perf`).
- Process-level tests run dg under the scripted fake harness (`harnesses/fake.py`, which replaces the real harnesses when `DG_FAKE=1`; a live test keeps a real one beside it by setting `DG_FAKE` to that harness's name) and its fake orchestrator, through the fixtures in `tests/conftest.py`; a brief's `@` lines script the fake worker. `uv run python tests/smoke.py` is the end-to-end smoke run.
- A known bug is a `@pytest.mark.xfail(strict=True, reason=...)` test whose reason is a work item someone with no context can pick up; the fix removes the marker in the same commit. `uv run pytest -q -rx` lists them.

## Conventions

- No comments. A docstring, where one helps, is one sentence. No em or en dashes in any file.
- Commits that touch `delegate/` touch nothing else and use the `delegate` scope: `feat(delegate): add the thread state machine`.
