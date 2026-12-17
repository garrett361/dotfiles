# dg

Delegate tasks from one terminal coding agent to worker agents on any mix of harnesses and models. Steer running workers, answer their questions, receive results pushed back into your conversation, and tear everything down when the orchestrator exits.

`dg` models delegation as a tree of worker threads owned by a live orchestrator process (Claude Code, Codex, agy, or prime-agent). Each worker runs inside its own harness session with a self-contained brief and none of the orchestrator's history. It ports [T3 Code](https://github.com/pingdotgg/t3code)'s delegation model and model-facing wording (MIT-licensed) without T3's GUI or always-on server. For example, a fan-out review with a reducer:

```
orchestrator (codex)
├── reviewer-a  [claude / opus]          group=pr-review  (running)
├── reviewer-b  [agy / gemini-2.5-pro]   group=pr-review  (completed)
└── reducer     [codex / gpt-5]          --after a,b      (waiting for inputs)
```

Both reviewers run in parallel while you keep working, and the reducer starts automatically with their results once both settle. When a task settles, stalls, or asks a question, `dg` pushes a summary into the orchestrator's session where the harness allows it; otherwise `dg wait` returns it. Workers can record a one-line progress note with `dg note TEXT`; the latest note appears in `dg ls`, `dg status` and `dg watch`, and rides along on that task's next question, approval, stall or failure notice. Notes are best effort, so a worker keeps working when a write cannot be confirmed. A wait can report nested permission requests and stalls at any depth, one line per event. Only the user can approve a worker's permission request.

By design `dg` is a **thin delegation layer around the terminal harnesses you already run**: no web UI and no central daemon. Each worker runs under its own supervisor process and records plain JSON and Markdown files in a local state folder. `dg` does not create git worktrees; pass `--cwd` to run a worker in one you prepared. Briefs are stored verbatim, so keep secrets out of them.

## Install

Editable, with per-architecture paths so x86 and ARM nodes sharing one home do not collide:

```sh
arch=$(uname -m)
UV_TOOL_DIR=~/.local/share/uv/tools-$arch UV_TOOL_BIN_DIR=~/.local/bin/$arch \
    uv tool install --editable /path/to/dotfiles/delegate
```

On a single-architecture machine, `uv tool install --editable /path/to/dotfiles/delegate` installs `dg` directly into `~/.local/bin/dg`.

### Agent skills

`dg` bundles an Agent Skill at [skills/delegate/SKILL.md](skills/delegate/SKILL.md), with per-harness notes beside it. The skill is tiny and points the agent to `dg --help`, so its instructions cannot drift from the CLI. Install it and the orchestrator hooks once:

```sh
dg skills --install
```

This links the skill into `~/.claude/skills` and `~/.agents/skills`, merges Claude Code's mode-tracking hook into its settings, and refuses to overwrite anything it did not write; re-running it repairs an interrupted install. MCP entries and the Codex exec-policy rule are printed for you to apply. `dg skills` previews all of this without writing anything.

## Configure

Targets, routes, harness defaults, and limits live in `config.toml` in `${XDG_CONFIG_HOME:-~/.config}/delegate/`, or `DG_CONFIG_DIR`, or `dg --config-dir DIR` (the flag wins). An optional `config.local.toml` in the same folder is deep-merged over `config.toml` before variable expansion and validation for per-host overrides. The folder may also hold a `README.md` of delegation preferences that orchestrators read before their first delegation; `dg capabilities` prints its path.

Start from [examples/config.toml](examples/config.toml). A minimal version:

```toml
[limits]
max_mode = "auto"
default_runtime_mode = "auto"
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

`dg --help` opens with the full workflow guide and `dg <command> --help` documents every flag; they are the single source of truth, and every refusal names a concrete `next` command.

```sh
dg capabilities                  # targets, modes, efforts and orchestrator capabilities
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
dg cancel [task_id]              # cancel work and nested delegates
dg close [task_id]               # end a thread and stop its workers

dg ls                            # thread tree, per-thread totals and group digests
dg usage                         # tokens and real versus notional cost
dg stats                         # aggregate settled task metrics on this machine
dg gc                            # remove settled records or scratch files

dg config check                  # validate configuration
dg doctor                        # check targets without starting a worker
dg route <start|stop> <name>     # manage a configured translator
dg skills                        # preview skill installation and setup
dg hook <harness> <event>        # receive a harness hook payload
dg mcp                           # serve MCP tools over stdio
```

`dg watch` follows a task's recorded events live from any shell, and its tmux pane keeps the final status and `dg status ID` pointer visible until dismissed.

## Examples

Delegate a task, steer it while it runs, and answer its question:

```sh
# Returns the task id immediately.
dg delegate coder --title "fix retry backoff" <<'EOF'
Update the retry backoff in src/client.py to cap at 30s and add a unit test.
Report the files changed and test output.
EOF

echo "Keep jitter deterministic in tests by injecting the RNG." | dg send a1b2 --mode steer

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

**One supervisor per worker thread.** Each `dg delegate` spawns a detached supervisor that owns the worker's harness session. Commands talk to it over a per-thread Unix socket under `$DG_RUNTIME_DIR` (default `/tmp/dg-<uid>/`), in an owner-only folder with peer UID checks; a runtime folder too long for a Unix socket path is refused before anything starts, and only the supervisor writes its thread and task records. After an upgrade, an idle thread moves to the new build on its next command; a running task finishes on the build that started it.

**A pure state machine.** Thread lifecycle lives in `delegate/machine.py`, which does no I/O: `step()` takes the current state and one input and returns `(new_state, effects)`. `delegate/supervisor.py` is the async shell that feeds it inputs and runs each effect under a timeout.

**The state folder.** State lives in `${DG_STATE_DIR:-~/.local/state/delegate}` with owner-only permissions, one folder per thread and per task, and records carry a `schema_version`. Task and turn metrics go to `metrics/` there, survive cleanup, and hold no prompts or results, though identifiers can reveal your configuration. `metrics_dir` or `DG_METRICS_DIR` moves them, and `dg stats` summarizes them.

**Teardown when the orchestrator exits.** Every process a worker spawns is recorded before its first prompt. When the orchestrator exits, the supervisor cancels active work and stops every recorded process group (`SIGTERM`, then `SIGKILL` after 2 s). Orphaned threads remain in `dg ls --all`, and another orchestrator can adopt one with `dg send <task_id>` where the harness can resume. A supervisor killed outright cannot clean up; a later `dg` command stops its recorded groups.

**Clean worker environments.** Workers receive an allowlisted environment, not the orchestrator's whole shell, and credentials never appear on a command line. A worker allowed to delegate further also gets the variables `config.toml` references.

For layer boundaries, invariants, and how to add a harness, see [AGENTS.md](AGENTS.md).

## Harness support

| Harness | Push channel | Steering | Questions | Modes |
| --- | --- | --- | --- | --- |
| `claude` | None (background `dg wait`) | Yes | Yes | All 4 + plan, resume |
| `codex` | `codex queue` (batched) | Yes | Yes | All 4 + plan, resume |
| `agy` | `agy agentapi send-message` | Yes (>= 1.5.0) | Yes | All 4 + plan, resume |
| `prime-agent` | `prime-agent send` | If advertised | No | `full-access` only |

For prime-agent, dg stops the session a worker opened when the worker ends and leaves prime-agent's sessions in its normal store; after a failed start, the task result names `prime-agent list` and `prime-agent stop ID`.

The four runtime modes are `approval-required`, `auto-accept-edits`, `auto`, and `full-access`. A worker inherits its orchestrator's mode, capped by `limits.max_mode` and the target's `mode_limit`, unless the target pins `mode`; `dg capabilities` shows the `effective_mode`.

Codex and ACP workers keep a task running while their background commands finish, then report in a continuation turn.

On Linux, Codex's sandbox requires `bwrap` (bubblewrap); on Ubuntu 24.04, install `apparmor-profiles`, copy `/usr/share/apparmor/extra-profiles/bwrap-userns-restrict` to `/etc/apparmor.d/`, and load it with `apparmor_parser -r` so unprivileged user namespaces are allowed. Inside containers where user namespaces are restricted, the sandbox cannot run, so pin the target to `mode = "full-access"` in `config.local.toml` on that host.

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

With `--json`, commands print an `ok` result or a structured error with its kind, message, and next step; `dg wait --help` lists wait exit codes.

`dg mcp` serves the delegation verbs as typed MCP tools over stdio, reloads `config.toml` on each call, and tears down its threads when stdin closes or it receives `SIGTERM` or `SIGHUP`. It omits `approve` and `deny`, which require a real terminal with no agent in its ancestry.

### Codex MCP approvals

For a Codex orchestrator, preapprove dg's tools so each call skips Codex's approval review (Codex 0.154.0 accepts this key; per-tool overrides and managed policy still apply):

```toml
[mcp_servers.dg]
command = "dg"
args = ["mcp"]
default_tools_approval_mode = "approve"
```
