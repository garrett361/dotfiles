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

One-way layers, ranked in `tests/test_structure.py`. At the bottom, types, config, modes, usage, prompt keys, metrics aggregation (`stats.py`) and the records (`model.py`). Above them `machine.py`, the thread state machine: pure, no I/O, `step()` returns `(state, effects)`. Beside it `store.py`, `prompts/render.py` and `harnesses/base.py`. Above those, `skills.py` installs skills and hooks, and `metrics.py` writes task and turn measurements. Beside them are process and protocol modules (`control.py`, `env.py`, `owner.py`, `procs.py`, `routes/`, one module per harness, `acp.py` shared by agy and prime-agent, `fake.py` for tests). On top, `supervisor.py`, the I/O shell that feeds `step()` and runs its effects, and `delegate.py`, the async operations that `cli.py` calls. `registry.py`, the composition root, wires harnesses, routes, store and spawner; the core takes `Harnesses`, `Spawner` and `Deps`, never `registry`.

## Principles and invariants

- Harness protocol handling draws on [T3 Code](https://github.com/pingdotgg/t3code) (MIT-licensed); docstrings cite the T3 source where a quirk came from.
- Push when the orchestrator's harness can be woken and no `dg wait` is attached; otherwise `dg wait` pulls. Codex batches results per idle period (`tests/test_machine.py`, `tests/test_delivery.py`).
- Parallelism is a core goal: `dg start` returns at once, and `dg wait` with no ids returns the next event among the caller's tasks (`tests/test_concurrency.py`, `tests/test_perf.py`).
- Fail fast at the boundary: every invalid CLI input is refused before any side effect (no task, folder or process), naming the accepted values and a `next` (`tests/test_failfast.py`).
- Status and phase change only in `machine.py`: in `step()` and the pure `new_task()` and `lost()` (`tests/test_structure.py`).
- Pure functions decide from facts and return closed values; I/O code gathers those facts, rechecks any that can change across an unlock, and applies the decision under the required locks (`tests/test_structure.py`).
- Every effect and every session open has a timeout. A failure is stepped as `EffectFailed` before the next input; a failed gating effect drops the rest of its batch, a `BEST_EFFORT` one does not; every caller is answered (`tests/test_failure_paths.py`).
- One supervisor per worker thread: `dg start` spawns a detached supervisor that owns `thread.json` and `task.json` after creation and serves a per-thread Unix socket under `$DG_RUNTIME_DIR` (default `/tmp/dg-<uid>/`) with owner-only permissions and peer UID checks (a path too long for a Unix socket is refused before anything starts). Once the supervisor dies, commands can mark its task lost or claim its result under the owner lock (`tests/test_store.py`). After a compatible upgrade, `dg` can replace an idle supervisor if the harness supports resume.
- State lives in `${DG_STATE_DIR:-~/.local/state/delegate}` with owner-only permissions, one folder per thread and per task. Record reads ignore unknown fields; listing and waiting skip unreadable history. `limits.idle_close_s` defaults to 3600 seconds for new threads.
- Workers receive an allowlisted environment, not the orchestrator's whole shell, and credentials never appear on a command line. A worker allowed to delegate further also gets the variables `config.toml` references.
- Permissions have four levels (`approval-required`, `auto-accept-edits`, `auto`, `full-access`). A worker inherits its orchestrator's permissions (or `limits.unknown_parent_permissions` when unknown), capped by `limits.max_permissions`; a target's `permissions` pin replaces the parent bound while still respecting `limits.max_permissions`.
- Every worker process is in `procs.jsonl` before its first prompt. Teardown records and stops its remaining descendants as well as its process group (`SIGTERM`, then `SIGKILL` after 2 s). Linux supervisors are child subreapers, so orphaned descendants, including `setsid` children, remain owned until cleanup; each tick reaps adopted zombies that are not recorded workers, never with a blanket `waitpid(-1)`, and lineage ignores a supervisor that only adopted the caller (`tests/test_failure_paths.py`, `tests/test_lineage.py`).
- Known teardown limit: SIGKILL or OOM death of the supervisor prevents its cleanup. Linux kills the worker leader through its parent-death signal; macOS does not. A later dg command detects the lost supervisor and stops recorded groups. Detached descendants not yet recorded can survive that recovery; macOS also cannot recover descendants already reparented outside its live tree. dg has no external systemd scope or guardian.
- When an orchestrator exits, its workers stop and its threads become adoptable: `dg queue WORKER_ID --adopt` from another orchestrator adopts one and resumes the worker where the harness can resume, keeping its permissions unless the new orchestrator could not launch its stored target that high, in which case they drop to that limit (`tests/test_ux.py`).
- Depth and limits come from process ancestry plus `dg`'s records: a `dg` supervisor in the caller's ancestry with no matching record gets `lineage_mismatch`, a detached caller `owner_not_found`, and nested delegations read the root thread's recorded config. A road bump against accidental recursion, not a barrier against a same-user agent (`tests/test_lineage.py`).
- While dg iterates, it makes no compatibility promises. A commit that breaks on-disk state or the control protocol names the break and gives the one-time cleanup command in its message.
- Help is authoritative. `dg --help` opens with a quickstart. Add `--verbose` for the workflow guide (`prompts/help/guide.md`) or full command help. `SKILL.md` points to the guide (`tests/test_skills.py`).
- Documentation has one home per kind of fact: command semantics in help, every config setting in `docs/configuration.md` (`tests/test_structure.py` fails when a setting is missing or stale), and the core workflow and install in `README.md`, which changes only when those do and never copies flags.

## Structure

`tests/test_structure.py` enforces these:

- A module imports only from a strictly lower rank in `RANK`, counting imports inside functions and under `if TYPE_CHECKING:`; a new module needs a rank.
- Only `cli` imports `registry`; only `registry` and same-subpackage modules import a specific harness or route, or use `importlib`. `harnesses/` and `routes/` import only `types`, `config`, `usage`, `model`, `harnesses.base`, `routes.base` and their own package.
- `machine.py` is pure: allowlisted imports, no `async`. Tasks come only from `asyncio.TaskGroup`, never `create_task` or `ensure_future`.
- `__init__.py` files are empty. No comments anywhere, which also bars `noqa` and `ty: ignore`.
- No harness name in a string literal outside `harnesses/` and `prompts/`; no prose-like literal (three or more words) outside `prompts/`, except, in `harnesses/` only, a literal passed directly to `re.compile`. Docstrings are exempt unless they reach a model (`__doc__`). Log lines use `key=value` fields.
- Records are `@dataclass(frozen=True, kw_only=True, slots=True)` with no `list`, `dict` or `set` field, validated through `TypeAdapter` with `__pydantic_config__ = FORBID`; nothing subclasses `BaseModel`.
- Every `match` ends in `case _: assert_never(subject)` with exactly the subject (`assert_never((state.phase, item))` for a tuple); parse open protocol input into closed types first.
- `dg --help` loads no runtime dependency: import inside the function that needs it.

ty treats warnings as errors and requires `@override` (from `typing_extensions` on Python 3.11).

## Model-facing text

Each command has one ordered schema for TSV and JSON Lines. Test exact records on both streams. Pushes use wait TSV. Publish immutable payloads before recording delivery.

Model-facing text lives under `delegate/prompts/` in `base/catalog.toml` for short strings and Markdown files for documents. Override either with `<harness>/<key>.md`.

## Generic only, no secrets

The repo is public: no endpoint hosts, key variable names, team headers, internal model ids or prices; those come from the environment (`tests/test_structure.py`, `tests/test_secrets.py`). The config folder is `${XDG_CONFIG_HOME:-~/.config}/delegate/`, or `DG_CONFIG_DIR`, or `--config-dir` (the flag wins). It holds `config.toml` (and optional `config.local.toml`) and may hold other files, especially a `README.md` orchestrators read before their first delegation; `dg` never parses them. The folder may be public, so every string value and table key in `config.toml` may be a `$NAME` reference, expanded only in memory, and `api_key_env` values must expand to a variable name. An unset variable disables only the entry that uses it (and entries on that route); anywhere else it refuses the config (`tests/test_config.py`). Examples use `example.com` and `EXAMPLE_` names; public upstream URLs require an explicit scan allowlist entry. Never print, log, record or pass on a command line a key or token.

Metrics belong in the private state folder, or a private `metrics_dir` / `DG_METRICS_DIR`, never the config folder. They contain identifiers and measurements (counts, timestamps, outcomes and costs), not prompts, results or tool arguments. Renaming, retyping or removing a field requires bumping `schema_version`. Readers tolerate missing and unknown fields.

## Harness support and quirks

| Harness | Push channel | Steering | Questions | Permissions and features |
| --- | --- | --- | --- | --- |
| `claude` | None (background `dg wait`) | Yes | Yes | All 4 + resume |
| `codex` | `codex queue` (batched) | Yes | No | All 4 + resume |
| `agy` | `agy agentapi send-message` | If advertised | Yes | All 4 + resume |
| `prime-agent` | `prime-agent send` | If advertised | No | `full-access` only |

- Each `prime-agent` worker thread runs its own daemon with the worker's allowlisted environment; sessions stay in prime-agent's normal store.
- Codex and ACP workers keep a task running while their background commands finish, then report in a continuation turn. An ACP silence timeout fails the task with `silence_expired`.
- agy accepts only model names from its own Gemini list, so a `proxy` route's `models` table maps each agy name to the upstream model it calls.
- Codex and Claude forward `direct` route headers on model requests. A `proxy` `route` translates agy requests to OpenAI chat completions and forwards Gemini's thinking level or budget as upstream `reasoning_effort`.
- To allow simple `dg` commands outside the Codex sandbox, add `prefix_rule(pattern=["dg"], decision="allow")` to a file under `~/.codex/rules/`. Managed policy can still restrict them.
- On Linux, Codex's sandbox requires `bwrap` (bubblewrap); on Ubuntu 24.04, install `apparmor-profiles`, copy `/usr/share/apparmor/extra-profiles/bwrap-userns-restrict` to `/etc/apparmor.d/`, and load it with `apparmor_parser -r` so unprivileged user namespaces are allowed. Inside containers without user namespaces, pin the target to `permissions = "full-access"` in `config.local.toml` (with `limits.max_permissions = "full-access"`).

## Adding a harness

- Implement `Harness`, the two roles and `Session` (and `Steering` if it can steer) in `harnesses/<name>.py`, protocol mechanics only; ACP harnesses share `acp.py`.
- `Session` methods return once the harness accepts or rejects the call (a rejected steer raises `HarnessError(kind="steer_rejected")`); a turn ends only as `TurnEnded`, with a unique turn id. `pids` lists every process it starts (use `harnesses.base.spawn` and `end`).
- Expose orchestrator `skill_directories` and `setup_hooks` for `dg skills --install`, and worker `effort_values()` for accepted effort values.
- Ignore progress-free heartbeats as activity. Hold tasks for commands that outlive the prompt and their continuation replies; preserve usage and cancellation across continuations.
- Record in the transport; commit scrubbed replay fixtures, one scenario per file. Add a `@pytest.mark.live` test that skips without the binary or credentials.
- Register the harness session variable in `SESSION_ENVS` in `harnesses/base.py`.
- Wire it in `registry.harnesses()` and rank it in `RANK`.

## Tests

- Tests assert behavior (outputs, state changes, exceptions, side effects), not existence.
- `slow` marks measured subprocess workflows and soak checks; they remain mandatory in the full gate.
- `linux` and `macos` mark tests for one platform; `tests/conftest.py` skips them on the other (`tests/test_platform_markers.py`).
- `live` tests drive real harnesses and skip without their private values; `perf` tests measure time and memory.
- Process tests run `dg` under the fake harness (`DG_FAKE=1`; `DG_FAKE=<harness>` keeps that real one beside it) and its fake orchestrator through `tests/conftest.py`; a brief's `@` lines script the worker. `uv run python tests/smoke.py` runs end to end.
- Fix bugs red/green: failing test first, then the fix. A known bug is a `@pytest.mark.xfail(strict=True, reason=...)` test whose reason is a self-contained work item; the fix removes the marker.
- Working on `dg` with `dg`: run `install.sh` from the main checkout so its editable install tracks `main` for daily use. Develop in a separate worktree and merge into `main` only after the full gate passes. Workers must never run the suite from a live worktree or with the user's config. They run it from a commit snapshot with their own `DG_STATE_DIR`, `DG_CONFIG_DIR` and `DG_RUNTIME_DIR`.

## Conventions

- No comments; a docstring, where one helps, is one sentence. No em or en dashes in any file.
- In docs and help, dg's named concepts (`target`, `route`, `worker`, `task`, `group`) are in code style when used as terms.
- Commits that touch `delegate/` touch nothing else and use the `delegate` scope: `feat(delegate): add the thread state machine`.
