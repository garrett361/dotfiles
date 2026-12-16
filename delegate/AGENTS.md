# delegate (`dg`)

`dg` lets one coding agent (the orchestrator) hand work to other agent programs and models (workers): start them, steer them, answer their questions, collect their results, and stop them all when the orchestrator exits. Nothing here reads or imports outside `delegate/`, so `git subtree split --prefix=delegate` extracts it.

## The one check

Run it from `delegate/` before every commit:

```sh
uv run ruff format --check . && uv run ruff check . && uv run ty check delegate && uv run pytest -q -m "not live and not perf and not slow" -n auto --dist worksteal
```

The full gate also runs `uv run pytest -q -m "slow and not live and not perf" -n auto --dist worksteal`, smoke, and the requested performance tests.

Set `DG_PRIVATE_PATTERNS` to a file of regexes outside the repo, one per line, to also scan for your private strings.

## Architecture

One-way layers, ranked in `tests/test_structure.py`. At the bottom, types, config, modes, usage, record versions, prompt keys, metrics aggregation (`stats.py`) and the records (`model.py`). Above them `machine.py`, the thread state machine: pure, no I/O, `step()` returns `(state, effects)`. Beside it `store.py`, `prompts/render.py` and `harnesses/base.py`. Above those, `skills.py` installs skills and hooks, and `metrics.py` writes task and turn measurements. Beside them are process and protocol modules (`control.py`, `env.py`, `owner.py`, `procs.py`, `routes/`, one module per harness, `acp.py` shared by agy and prime-agent, `fake.py` for tests). On top, `supervisor.py`, the I/O shell that feeds `step()` and runs its effects, and `delegate.py`, the async operations that `cli.py` and `mcp_server.py` both call. `registry.py`, the composition root, wires harnesses, routes, store and spawner; the core takes `Harnesses`, `Spawner` and `Deps`, never `registry`.

## Principles and invariants

- T3 Code is the reference: port its behavior and wording, citing file and line (`tests/test_modes.py`, `tests/test_prompts.py`, `tests/test_machine.py`).
- Push when the orchestrator's harness can be woken and no `dg wait` is attached; otherwise `dg wait` pulls. Results reserved for an `--after` reducer are not pushed; Codex batches results per idle period (`tests/test_machine.py`, `tests/test_delivery.py`).
- Parallelism is a core goal: `dg delegate` returns at once, and `dg wait` with no ids returns the next event among the caller's tasks (`tests/test_concurrency.py`, `tests/test_perf.py`).
- Fail fast at the boundary: every invalid CLI or MCP input is refused before any side effect (no task, folder or process), naming the accepted values and a `next` (`tests/test_failfast.py`).
- Status and phase change only in `machine.py`: in `step()` and the pure `new_task()` and `lost()` (`tests/test_structure.py`).
- Every effect and every session open has a timeout. A failure is stepped as `EffectFailed` before the next input; a failed gating effect drops the rest of its batch, a `BEST_EFFORT` one does not; every caller is answered (`tests/test_failure_paths.py`).
- Only the supervisor writes `thread.json` and `task.json` after creation; commands read, mark a dead supervisor's task lost under the owner lock, or claim a settled result once through a read receipt that `Store.task` overlays, never the record itself (`tests/test_store.py`, `tests/test_upgrade.py`).
- Every worker process is in `procs.jsonl` before its first prompt. Teardown records and stops its remaining descendants as well as its process group. Linux supervisors are child subreapers, so orphaned descendants, including `setsid` children, remain owned until cleanup; each tick reaps adopted zombies that are not recorded workers, never with a blanket `waitpid(-1)`, and lineage ignores a supervisor that only adopted the caller (`tests/test_failure_paths.py`, `tests/test_lineage.py`).
- Known teardown limit: SIGKILL or OOM death of the supervisor prevents its cleanup. Linux kills the worker leader through its parent-death signal; macOS does not. A later dg command detects the lost supervisor and stops recorded groups. Detached descendants not yet recorded can survive that recovery; macOS also cannot recover descendants already reparented outside its live tree. dg has no external systemd scope or guardian.
- When an orchestrator exits, its workers stop and its threads become adoptable: `dg send ID` from another orchestrator adopts one and resumes the worker where the harness can resume (`tests/test_ux.py`).
- Depth and limits come from process ancestry plus `dg`'s records: a `dg` supervisor in the caller's ancestry with no matching record gets `lineage_mismatch`, a detached caller `owner_not_found`, and nested delegations read the root thread's recorded config. A road bump against accidental recursion, not a barrier against a same-user agent (`tests/test_lineage.py`).
- State survives upgrades: versioned state uses `schema_version`, metrics lines use `v`, and additive fields have defaults. Metrics readers ignore unknown fields; persisted dataclass readers remain strict. Unknown newer versions and mismatched control `protocol_version` values are refused (`tests/test_compatibility.py`, `tests/test_stats.py`). Each supervisor records its build id in a thread sidecar at startup, a file no older build reads; a CLI reading a different or unrecorded one treats it as stale, so an idle thread's supervisor is replaced under the owner's lock, or retired when its harness cannot resume so a wait consumes the settled result once, while a running task keeps the supervisor it started with (`tests/test_upgrade.py`).
- Help is the single source of truth: `dg --help` opens with the workflow guide (`prompts/help/guide.md`, also returned by MCP capabilities) and each command's help documents its flags. Features (groups, reducers, digests, scratch folders, effort, usage, metrics, `dg stats`, plan state) are described only there: `SKILL.md` points to it, a harness's `NOTES.md` holds facts about that harness only, and this file does not restate flags (`tests/test_skills.py`).
- `README.md` is the overview for people: a change that adds or changes something a user sees (a command, a config key, a harness, a metrics file) updates the README's high-level description in the same change. The README summarizes and points to `--help`; it never copies flags.

## Structure

`tests/test_structure.py` enforces these:

- A module imports only from a strictly lower rank in `RANK`, counting imports inside functions and under `if TYPE_CHECKING:`; a new module needs a rank.
- Only `cli` imports `registry`; only `registry` and same-subpackage modules import a specific harness or route, or use `importlib`. `harnesses/` and `routes/` import only `types`, `config`, `usage`, `model`, `harnesses.base`, `routes.base` and their own package. `mcp_server.py` never imports `machine`, `store`, `control` or `supervisor`.
- `machine.py` is pure: allowlisted imports, no `async`. Tasks come only from `asyncio.TaskGroup`, never `create_task` or `ensure_future`.
- `__init__.py` files are empty. No comments anywhere, which also bars `noqa` and `ty: ignore`.
- No harness name in a string literal outside `harnesses/` and `prompts/`; no prose-like literal (three or more words) outside `prompts/`, except, in `harnesses/` only, a literal passed directly to `re.compile`. Docstrings are exempt unless they reach a model (`__doc__`, or an MCP `tool`, `prompt` or `resource`). Log lines use `key=value` fields.
- Records are `@dataclass(frozen=True, kw_only=True, slots=True)` with no `list`, `dict` or `set` field, validated through `TypeAdapter` with `__pydantic_config__ = FORBID`; nothing subclasses `BaseModel`. MCP tool results are `TypedDict`s, since the MCP SDK derives output schemas from them.
- Every `match` ends in `case _: assert_never(subject)` with exactly the subject (`assert_never((state.phase, item))` for a tuple); parse open protocol input into closed types first.
- `dg --help` loads no runtime dependency: import inside the function that needs it.

ty treats warnings as errors and requires `@override` (from `typing_extensions` on Python 3.11).

## Model-facing text

Everything a model or agent reads (briefs, results, questions, errors, `next` hints, help, MCP descriptions) is a template under `delegate/prompts/`: `base/`, with overrides in `<harness>/`. Code produces typed values; `prompts/render.py` turns them into text. Base wording follows T3 Code's, with `dg`'s command names.

## Generic only, no secrets

The repo is public: no endpoint hosts, key variable names, team headers, internal model ids or prices; those come from the environment (`tests/test_structure.py`, `tests/test_secrets.py`). The config folder is `${XDG_CONFIG_HOME:-~/.config}/delegate/`, or `DG_CONFIG_DIR`, or `--config-dir` (the flag wins). It holds `config.toml` (and optional `config.local.toml`) and may hold other files, especially a `README.md` orchestrators read before their first delegation; `dg` never parses them. The folder may be public, so every string value and table key in `config.toml` may be a `$NAME` reference, expanded only in memory, and `key_env` values must expand to a variable name. An unset variable disables only the entry that uses it (and entries on that route); anywhere else it refuses the config (`tests/test_config.py`). Examples use `example.com` and `EXAMPLE_` names; public upstream URLs require an explicit scan allowlist entry. Never print, log, record or pass on a command line a key or token.

Metrics belong in the private state folder, or a private `metrics_dir` / `DG_METRICS_DIR`, never the config folder. They contain identifiers and measurements (counts, timestamps, outcomes and costs), not prompts, results or tool arguments.

## Adding a harness

- Implement `Harness`, the two roles and `Session` (and `Steering` if it can steer) in `harnesses/<name>.py`, protocol mechanics only; ACP harnesses share `acp.py`.
- `Session` methods return once the harness accepts or rejects the call (a rejected steer raises `HarnessError(kind="steer_rejected")`); a turn ends only as `TurnEnded`, with a unique turn id. `pids` lists every process it starts (use `harnesses.base.spawn` and `end`).
- Expose orchestrator `skill_directories` and `setup_hooks` for `dg skills --install`, worker `effort_values()` for accepted effort values, and orchestrator `meta_session()` when MCP metadata identifies the session.
- Ignore progress-free heartbeats as activity. Hold tasks for commands that outlive the prompt and their continuation replies; preserve usage and cancellation across continuations.
- Record in the transport; commit scrubbed replay fixtures, one scenario per file. Add a `@pytest.mark.live` test that skips without the binary or credentials.
- Wire it in `registry.harnesses()` and rank it in `RANK`.

## Tests

- Tests assert behavior (outputs, state changes, exceptions, side effects), not existence.
- `slow` marks measured subprocess workflows and soak checks; they remain mandatory in the full gate.
- `linux` and `macos` mark tests for one platform; `tests/conftest.py` skips them on the other (`tests/test_platform_markers.py`).
- `live` tests drive real harnesses and skip without their private values; `perf` tests measure time and memory.
- Process tests run `dg` under the fake harness (`DG_FAKE=1`; `DG_FAKE=<harness>` keeps that real one beside it) and its fake orchestrator through `tests/conftest.py`; a brief's `@` lines script the worker. `uv run python tests/smoke.py` runs end to end.
- Fix bugs red/green: failing test first, then the fix. A known bug is a `@pytest.mark.xfail(strict=True, reason=...)` test whose reason is a self-contained work item; the fix removes the marker.
- Working on `dg` with `dg`: run `install.sh` from the main checkout so its editable install tracks `main` for daily use. Develop in a separate worktree and merge into `main` only after the full gate passes. Workers must never run the suite from a live worktree or with the user's config. They run it from a commit snapshot with their own `DG_STATE_DIR`, `DG_CONFIG_DIR` and `DG_RUNTIME_DIR`. A snapshot without git history sets `DG_TEST_PREVIOUS_PROJECT` to an exported copy of the previous build, which `tests/test_upgrade_process.py` otherwise reads from git. After a merge, idle threads move to the new build on their next command, and running tasks finish on the build that started them.

## Conventions

- No comments; a docstring, where one helps, is one sentence. No em or en dashes in any file.
- Commits that touch `delegate/` touch nothing else and use the `delegate` scope: `feat(delegate): add the thread state machine`.
