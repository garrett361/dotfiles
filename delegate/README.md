# dg

Delegate tasks from one terminal coding agent to worker agents on any mix of harnesses and models. Launch returns task IDs immediately. Queue follow-ups, steer a live turn, cancel one task or close its whole thread. Sends and named answers support retries.

`dg` models delegation as a tree of worker threads owned by a live orchestrator process (Claude Code, Codex, agy, or prime-agent). Each worker runs inside its own harness session with a self-contained brief and none of the orchestrator's history. It adapts [T3 Code](https://github.com/pingdotgg/t3code)'s delegation model and model-facing wording (MIT-licensed) without T3's GUI or always-on server. For example, a fan-out review with a reducer:

```
orchestrator (codex)
├── reviewer-a  [claude / opus]          group=pr-review  (running)
├── reviewer-b  [agy / gemini-2.5-pro]   group=pr-review  (completed)
└── reducer     [codex / gpt-5]          --after a,b      (waiting for inputs)
```

Both reviewers run in parallel while you keep working, and the reducer starts automatically with their results once both settle. When a task settles, stalls, or asks a question, `dg` pushes a summary into the orchestrator's session where the harness allows it; otherwise `dg wait` returns it. Workers can record progress with `dg note`. A wait can report nested permission requests and stalls. Only the user can approve a worker's permission request.

By design `dg` is a **thin delegation layer around the terminal harnesses you already run**: no web UI and no central daemon. Each worker runs under its own supervisor process and records plain JSON and Markdown files in a local state folder. `dg` does not create git worktrees; pass `--cwd` to run a worker in one you prepared. State any worker role in the brief. Briefs are stored verbatim, so keep secrets out of them.

## Install

Editable, with per-architecture paths so x86 and ARM nodes sharing one home do not collide:

```sh
arch=$(uname -m)
UV_TOOL_DIR=~/.local/share/uv/tools-$arch UV_TOOL_BIN_DIR=~/.local/bin/$arch \
    uv tool install --editable /path/to/dotfiles/delegate
```

On a single-architecture machine, `uv tool install --editable /path/to/dotfiles/delegate` installs `dg` directly into `~/.local/bin/dg`.

### Agent skills

`dg` bundles an Agent Skill at [skills/delegate/SKILL.md](skills/delegate/SKILL.md), with per-harness notes beside it. The skill is tiny and points the agent to `dg --help --verbose`, so its instructions cannot drift from the CLI. Install it and the orchestrator hooks once:

```sh
dg skills --install
```

This links the skill into `~/.claude/skills` and `~/.agents/skills`, merges Claude Code's mode-tracking hook into its settings, and refuses to overwrite anything it did not write; re-running it repairs an interrupted install. MCP entries and the Codex exec-policy rule are printed for you to apply. `dg skills` previews all of this without writing anything.

## Configure

Targets, routes, harness defaults, and limits live in `config.toml` in `${XDG_CONFIG_HOME:-~/.config}/delegate/`, or `DG_CONFIG_DIR`, or `dg --config-dir DIR` (the flag wins). An optional `config.local.toml` in the same folder is deep-merged over `config.toml` before variable expansion and validation for per-host overrides. The folder may also hold a `README.md` of delegation preferences that orchestrators read before their first delegation; `dg capabilities` prints its path.

Start from [examples/config.toml](examples/config.toml). A minimal version:

```toml
[limits]
max_permissions = "auto"
unknown_parent_permissions = "auto"
max_depth = 1

[routes.example]
kind = "gemini-translator"
upstream = "https://llm.example.com/v1"
key_env = "EXAMPLE_API_KEY"
headers = { "X-Example-Team" = "$EXAMPLE_TEAM_ID" }
prices = "upstream"

[targets.coder]
harness = "claude"
model = "opus"
note = "careful implementation and refactors"

[targets.reviewer]
harness = "codex"
model = "gpt-5"
effort = "high"
note = "reviews and second opinions"

[targets.reader]
harness = "agy"
route = "example"
model = "gemini-2.5-pro"
note = "broad reading and test checks"
```

The config folder may be checked in, so keep secrets out of it. Any string value or table key may reference `$NAME` or `${NAME}`, expanded only in memory, and API keys appear only as `key_env`, naming the variable that holds the key. An unset variable disables only the target, route, or harness entry that uses it; anywhere else it refuses the config. Credential-looking values are refused.

Check the config with `dg config check`, and run `dg doctor` before a first delegation to check each target's binary, login, route, sandbox, and credential variables. A `gemini-translator` route serves a local Gemini-compatible proxy in front of an OpenAI-compatible endpoint and forwards Gemini's thinking level or budget as the upstream `reasoning_effort`, so `--effort` reaches agy models. Start and stop one with `dg route start NAME` and `dg route stop NAME`.

## Usage

`dg --help` opens with a quickstart. Add `--verbose` for the workflow guide or full command help (`dg <command> --help --verbose`).

```sh
dg capabilities                  # targets, permissions, efforts and delegation depth
dg models                        # available models (only Codex lists them)

dg delegate [target ...]         # start workers with a self-contained brief
dg send <task_id>                # follow up or redirect running work
dg status <task_id>              # task status, pending requests and result
dg note <text>                   # record worker progress on its current task
dg watch <task_id>               # follow a task's recorded events live
dg wait [task_ids ...]           # collect results, questions and notices
dg answer <task_id>              # answer a pending question (text, --brief-file or --option)

dg approve <task_id>             # approve from the user's terminal
dg deny <task_id>                # deny from the user's terminal
dg cancel [task_id]              # cancel one task, keeping queued follow-ups
dg close [task_id]               # end a thread and stop its workers

dg ls                            # bounded thread tree, subtree totals and group digests
dg usage                         # tokens and real versus notional cost
dg stats                         # aggregate settled task metrics on this machine
dg gc                            # remove inactive records or scratch files

dg config check                  # validate configuration
dg doctor                        # check targets without starting a worker
dg route <start|stop> <name>     # manage a configured translator
dg skills                        # preview skill installation and setup
dg hook <harness> <event>        # receive a harness hook payload
dg mcp                           # serve MCP tools over stdio
```

Group waits return outstanding events by default. Status and wait can select result fields or show extra task metadata. Large results and rejected responses include a preview and a private file path.

`dg wait` and `dg status` report known failure causes. A lost supervisor points to `dg doctor`.

`dg watch` follows a task's recorded events live from any shell, and its tmux pane keeps the final status and `dg status ID` pointer visible until dismissed.

## Examples

Sends queue separate tasks in order. Steering joins only the named running turn and can be refused. Closing a thread cancels its queue.

Delegate a task, steer it while it runs, and answer its question:

```sh
# Returns the task id immediately.
dg delegate coder --title "fix retry backoff" <<'EOF'
Update the retry backoff in src/client.py to cap at 30s and add a unit test.
Report the files changed and test output.
EOF

echo "Keep jitter deterministic in tests by injecting the RNG." | dg send a1b2 --delivery steer

# Collect the next unread event.
dg wait

dg answer a1b2 --option "Use exponential base 2"
```

Fan a review out to two targets with a shared output schema, then reduce both results:

```sh
dg delegate reviewer reader --group pr-review --title "review diff" \
    --output-schema review-schema.json --brief-file review-brief.md

# Starts once both inputs settle.
dg delegate coder --group pr-review --after a1b2,c3d4 --title "merge findings" <<'EOF'
Read every input report in the task inputs folder and produce one deduplicated action list.
EOF

dg wait --group pr-review --fields verdict,risk_count
```

## How it works

**One supervisor per worker thread.** Each `dg delegate` spawns a detached supervisor that owns the worker's harness session. Commands talk to it over a per-thread Unix socket under `$DG_RUNTIME_DIR` (default `/tmp/dg-<uid>/`), in an owner-only folder with peer UID checks; a runtime folder too long for a Unix socket path is refused before anything starts, and only the supervisor writes its thread and task records. Running tasks keep their supervisor. After a compatible upgrade, dg can replace an idle supervisor if the harness supports resume.

**A pure state machine.** Thread lifecycle lives in `delegate/machine.py`, which does no I/O: `step()` takes the current state and one input and returns `(new_state, effects)`. `delegate/supervisor.py` is the async shell that feeds it inputs and runs each effect under a timeout.

**The state folder.** State lives in `${DG_STATE_DIR:-~/.local/state/delegate}` with owner-only permissions, one folder per thread and per task. Task, turn and dg output metrics go to `metrics/` there, are never pruned automatically (see `dg gc --help`), and hold no prompts or results, though identifiers can reveal your configuration. `metrics_dir` or `DG_METRICS_DIR` moves them, and `dg stats --help` covers summaries and export. For large results, replies include a preview and the path to a private task file.

**Teardown when the orchestrator exits.** Every process a worker spawns is recorded before its first prompt. When the orchestrator exits, the supervisor cancels active work and stops every recorded process group (`SIGTERM`, then `SIGKILL` after 2 s). Orphaned threads remain in `dg ls --all --verbose`. Adoption preserves stricter permissions and plan mode from either side. To adopt a resumable orphan, see `dg send --help --verbose`. A supervisor killed outright cannot clean up; a later `dg` command stops its recorded groups.

**Clean worker environments.** Workers receive an allowlisted environment, not the orchestrator's whole shell, and credentials never appear on a command line. A worker allowed to delegate further also gets the variables `config.toml` references.

For layer boundaries, invariants, and how to add a harness, see [AGENTS.md](AGENTS.md).

## Harness support

| Harness | Push channel | Steering | Questions | Permissions and features |
| --- | --- | --- | --- | --- |
| `claude` | None (background `dg wait`) | Yes | Yes | All 4 + plan, resume |
| `codex` | `codex queue` (batched) | Yes | Yes | All 4 + plan, resume |
| `agy` | `agy agentapi send-message` | If advertised | Yes | All 4 + plan, resume |
| `prime-agent` | `prime-agent send` | If advertised | No | `full-access` only |

For prime-agent, dg stops the session a worker opened when the worker ends and leaves prime-agent's sessions in its normal store; after a failed start, the task result names `prime-agent list` and `prime-agent stop ID`.

The four permission levels are `approval-required`, `auto-accept-edits`, `auto`, and `full-access`. A worker inherits its orchestrator's permissions (or `limits.unknown_parent_permissions` when unknown), capped by `limits.max_permissions`; a target's `permissions` pin replaces the parent bound while still respecting `limits.max_permissions`. `dg capabilities` shows the effective permissions.

Codex and ACP workers keep a task running while their background commands finish, then report in a continuation turn. An ACP silence timeout fails the task with `silence_expired`.

On Linux, Codex's sandbox requires `bwrap` (bubblewrap); on Ubuntu 24.04, install `apparmor-profiles`, copy `/usr/share/apparmor/extra-profiles/bwrap-userns-restrict` to `/etc/apparmor.d/`, and load it with `apparmor_parser -r` so unprivileged user namespaces are allowed. Inside containers where user namespaces are restricted, the sandbox cannot run, so pin the target to `permissions = "full-access"` in `config.local.toml` on that host (with `limits.max_permissions = "full-access"`).

## Development

Keep your daily `dg` stable: install from the main checkout, develop in a separate worktree, and merge into `main` only after the full gate passes. Run the fast check before every commit:

```sh
uv sync
uv run ruff format --check .
uv run ruff check .
uv run ty check delegate
uv run pytest -q -m "not live and not perf and not slow" -n auto --dist worksteal
```

The full gate adds the slow lifecycle tests, `tests/smoke.py`, and the performance tests; see [AGENTS.md](AGENTS.md) for the commands and testing conventions.

## Agent mode (`--json` and `dg mcp`)

With `--json`, commands print an `ok` result or a structured error with its kind, message, and next step; `dg wait --help --verbose` lists wait exit codes.

`dg mcp` serves typed MCP tools over stdio with CLI verb names, snake_case fields and CLI durations (MCP waits default to 30 seconds and allow up to 45), reloads `config.toml` on each call, and tears down its threads when stdin closes or it receives `SIGTERM` or `SIGHUP`. It omits `approve` and `deny`, which require a real terminal with no agent in its ancestry. Results pair a short text summary with structuredContent. Restart MCP servers and refresh tool discovery after upgrading.

### Codex MCP approvals

For a Codex orchestrator, preapprove dg's tools so each call skips Codex's approval review (Codex 0.154.0 accepts this key; per-tool overrides and managed policy still apply):

```toml
[mcp_servers.dg]
command = "dg"
args = ["mcp"]
default_tools_approval_mode = "approve"
```
