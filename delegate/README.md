# dg

Delegate tasks from one terminal coding agent to worker agents on any mix of harnesses and models. Steer running workers, answer their questions, receive results pushed back into your conversation, and tear everything down when the orchestrator exits.

`dg` models delegation as a tree of worker threads owned by a live orchestrator process (Claude Code, Codex, agy, or prime-agent). Each worker runs inside its own harness session with a self-contained brief and none of the orchestrator's history, so you can combine model families and harnesses in parallel without leaving your own terminal agent. It re-implements [T3 Code](https://github.com/pingdotgg/t3code)'s delegation model and model-facing wording (MIT-licensed) without T3's GUI or always-on server. For example, a fan-out review with a reducer:

```
orchestrator (codex)
├── reviewer-a  [claude / opus]          group=pr-review  (running)
├── reviewer-b  [agy / gemini-2.5-pro]   group=pr-review  (completed)
└── reducer     [codex / gpt-5]          --after a,b      (waiting for inputs)
```

Start both reviewers in parallel and keep working while they run. Steer a running worker mid-turn, answer a clarifying question it raises, or let both finish so the reducer automatically starts with their results and a `manifest.json` in an `inputs/` folder inside its scratch folder. When a task settles, stalls, or asks a question, `dg` pushes a summary into the orchestrator's session where push is available and no wait is attached; otherwise, `dg wait` returns it. Approval requests are never pushed; only the user can approve them.

By design `dg` is a **thin delegation layer around the terminal harnesses you already run**: no web UI, no central daemon, and no hidden workspace magic. Every worker runs under a per-thread supervisor and records plain JSON and Markdown files in a local state folder. `dg` does not create git worktrees for you. Credential environment variables are passed to workers without being written to config files, command lines, or state. Briefs are stored verbatim, so keep secrets out of them. `dg --help` and `dg <command> --help` are the single source of truth for flags and workflow details.

## Install

Editable, with per-architecture paths so x86 and ARM nodes sharing one home do not collide:

```sh
arch=$(uname -m)
UV_TOOL_DIR=~/.local/share/uv-tools-$arch UV_TOOL_BIN_DIR=~/.local/bin/$arch \
    uv tool install --editable /path/to/dotfiles/delegate
```

On a single-architecture machine, `uv tool install --editable /path/to/dotfiles/delegate` installs `dg` directly into `~/.local/bin/dg`.

## Configure

Your targets, routes, harness defaults, and limits live in `config.toml` inside the config folder: `${XDG_CONFIG_HOME:-~/.config}/delegate/` by default, overridden by `DG_CONFIG_DIR` or `dg --config-dir DIR` (the flag wins). Besides `config.toml`, the config folder may hold other files for agents, especially a `README.md` of delegation preferences that orchestrators read before their first delegation; `dg` does not parse those files and `dg capabilities` prints the folder path and `README.md` location.

Start from [examples/config.toml](examples/config.toml). A minimal config with a native harness and a `gemini-translator` route to an OpenAI-compatible endpoint looks like this:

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

The config folder may be checked in and symlinked, so keep secrets out of `config.toml`. Every string value and table key may reference environment variables as `$NAME` or `${NAME}`, expanded only in memory. API keys appear only as `key_env` fields naming the environment variable that holds the key (or a reference that expands to that variable name). A target, route, or harness entry referencing an unset variable becomes unavailable on that machine (along with any target or harness using an unavailable route) while the rest of the config still loads; an unset variable anywhere else refuses the config. `dg` refuses values that expand to credential-looking strings and fields named like keys, tokens, secrets, passwords, auth headers, or cookies, and warns on literal values that look like credentials.

Validate your config at any time with `dg config check`, and run `dg doctor` before a first delegation to check each target's binary, login, route, sandbox prerequisites, and which provider credential variables reach the worker; names are reported, never values. Routes of kind `gemini-translator` serve a local Gemini-compatible proxy in front of an OpenAI-compatible chat endpoint; it forwards Gemini's thinking level, or thinking budget (0 is `none`, up to 2048 `low`, 8192 `medium`, 24576 `high`, above that `xhigh`, and the dynamic budget `high`), as the upstream's `reasoning_effort`, so `--effort` on agy targets reaches the model; manage them explicitly with `dg route start NAME` and `dg route stop NAME` (and see `dg config --help` for pricing and stall-interval settings).

## Agent skills

`dg` bundles an Agent Skill at [skills/delegate/SKILL.md](skills/delegate/SKILL.md) alongside per-harness guidance in `skills/delegate/<harness>/NOTES.md`. The skill stays intentionally tiny and points the agent to `dg --help`, which embeds the full workflow guide so instructions cannot drift from the CLI.

Install the skill and orchestrator hooks once:

```sh
dg skills --install
```

The installer links into `~/.claude/skills` for Claude Code and `~/.agents/skills` for Codex, agy and prime-agent. It merges Claude's mode-tracking hook into settings without disturbing unrelated hooks, repairs links it owns, and refuses foreign destinations or invalid settings JSON. Repeating installation repairs interrupted installs without duplicating hooks. MCP entries and other setup, including the Codex exec-policy rule, are printed for you to apply separately.

`dg skills` previews the bundle, destinations and setup without writing anything. See `dg skills --help` for custom destinations and settings files. `dg capabilities` reports the orchestrator's harness notes, and workers can use skills visible to their own harness.

## Usage

Run `dg --help` for the full delegation workflow guide and `dg <command> --help` for flags; `dg wait --help` documents wait outcomes and exit codes. The commands fall into five groups:

```sh
dg capabilities                  # targets, modes, efforts and orchestrator capabilities
dg models                        # available models (only Codex lists them)

dg delegate [target ...]         # start workers with a self-contained brief
dg send <task_id>                # follow up or redirect running work
dg status <task_id>              # task status, pending requests and result
dg wait [task_ids ...]           # collect results, questions and notices
dg answer <task_id>              # answer a pending question (text, --brief-file or --option)

dg approve <task_id>             # approve from the user's terminal
dg deny <task_id>                # deny from the user's terminal
dg cancel [task_id]              # cancel work and nested delegates
dg close [task_id]               # end a thread and stop its workers

dg ls                            # thread tree and group digests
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

`dg --help` and `dg <command> --help` are the single source of truth for all flags, defaults, and error recovery hints. Every refusal names a concrete `next` command to run.

A task's result is the worker's last message; when an earlier message is at least 200 characters and four times longer, the result adds a notice and a `next` that reads the last three messages. Background continuations preserve the preceding report alongside their final response. Message inspection accepts negative slices for recent messages; see `dg status --help`. Reducer status identifies pending input tasks and records unsuccessful inputs supplied when execution began; see `dg ls --help`.

## Examples

Delegate a single task, steer it while it is running, and answer a clarifying question if it asks one:

```sh
# Start a worker in the background; dg delegate prints the task id immediately.
dg delegate coder --title "fix retry backoff" <<'EOF'
Update the retry backoff in src/client.py to cap at 30s and add a unit test.
Report the files changed and test output.
EOF

# Redirect the running worker between tool calls.
echo "Keep jitter deterministic in tests by injecting the RNG." | dg send a1b2 --mode steer

# Follow-up sends reuse the task id; a no-id wait collects the next unread event.
dg wait

# If the worker pauses on a question, answer it directly (use --option for choices).
dg answer a1b2 --option "Use exponential base 2"
```

Run a parallel fan-out review across two targets with a shared JSON output schema, read the digest, and feed both results into a reducer:

```sh
# Start two reviewers in one group; both validate before either starts.
dg delegate reviewer reader --group pr-review --title "review diff" \
    --output-schema review-schema.json --brief-file review-brief.md

# Queue a reducer that starts automatically once both inputs settle.
dg delegate coder --group pr-review --after a1b2,c3d4 --title "merge findings" <<'EOF'
Read every input report in the task inputs folder and produce one deduplicated action list.
EOF

# Inspect selected schema fields; long values are marked [truncated].
dg ls --group pr-review --fields verdict,risk_count

# Or wake on the next result, reading only those fields; dg status ID prints it whole.
dg wait --group pr-review --fields verdict,risk_count
```

Search for an ad-hoc model outside your configured targets and isolate a worker in a separate git worktree:

```sh
# Find an exact model id before delegating ad hoc.
dg models --harness codex --search mini

# Pass --cwd to run the worker in a separate worktree you prepared.
dg delegate --harness codex --model gpt-5-mini --cwd ../worktrees/exp --brief-file brief.md
```

Approve a worker's permission request from your own terminal and review token usage across the delegation tree:

```sh
# Permission approvals are refused when called by an agent; run them yourself.
dg approve a1b2

# Check priced spend; unavailable prices are flagged without hiding priced totals.
dg usage
```

## Metrics

`dg` records task and turn measurements as per-host JSONL files under the state folder's `metrics/tasks/` and `metrics/turns/` directories. They survive task cleanup and contain identifiers, timings, outcomes, counts and usage, without prompts, results or tool arguments. Keep the metrics directory private because identifiers and model names can reveal configuration. Set `metrics_dir` in configuration or `DG_METRICS_DIR` in the environment to store it elsewhere.

`dg stats` summarizes settled tasks on this machine, including success rate, wall time, tokens and cost, without starting workers or contacting providers. It supports grouping and date filtering; see `dg stats --help` for options, file schemas and aggregation rules. A column sums the tasks that report it and counts the rest as unknown, never as zero. Abrupt shutdown can leave missing records, and a crash between writing a task record and its receipt can produce duplicates; statistics count the first record for each task once.

Usage totals also show reasoning cost when token counts and pricing are available. Unknown reasoning counts make reasoning cost unknown in both text and JSON. Reasoning tokens are included in output tokens, and reasoning cost is already included in the corresponding real or notional total; do not add it again.

## How it works

**One supervisor per worker thread.** Each `dg delegate` creates a thread and task record, then spawns a detached supervisor process (`python -m delegate supervise <thread_id>`) that owns the worker harness session. Commands talk to a running supervisor over a per-thread Unix domain socket under `$DG_RUNTIME_DIR` (default `/tmp/dg-<uid>/`), protected by an owner-only (`0700`) socket folder and peer UID checks on Linux and macOS. The peer PID is used to verify that permission decisions come from a user terminal. While a supervisor runs, only that supervisor writes its thread and task records; commands read them or send control requests. Commands reconcile dead-supervisor records under the owner lock. When the installed build changes, the next command on an idle thread replaces its supervisor with one from the new build under the owner's lock; a running task keeps the supervisor that started it.

**A pure state machine.** Normal thread lifecycle transitions live in `delegate/machine.py`, which performs no I/O: `step()` takes the current state, capabilities, and one input (command, harness event, timer, or effect failure) and returns `(new_state, effects)` across phases (`dependencies`, `opening`, `running`, `checking`, `idle`, `closed`, `ended`). `delegate/supervisor.py` is the async I/O shell that feeds inputs to `step()` and runs each effect under a timeout.

**Push delivery per harness.** When a task settles, stalls, or asks a question and no `dg wait` is attached, the supervisor pushes a formatted delivery into the orchestrator's session when the orchestrator is top-level and its harness supports push (`codex queue`, `agy agentapi send-message`, or `prime-agent send`). For Codex, the supervisor waits until the orchestrator is between turns (checking the session rollout log) and batches ready completions into one delivery. Harnesses without push (Claude Code) and nested workers pull with `dg wait`; in Claude Code, running `dg wait` with no ids in the background wakes the session as soon as the next event arrives.

**The state folder.** State lives in `${DG_STATE_DIR:-~/.local/state/delegate}` with owner-only (`0700`) permissions: `threads/<id>/` holds `thread.json`, `events.jsonl`, `procs.jsonl`, and `supervisor.log`; `tasks/<id>/` holds `task.json`, `brief.md`, `prompt.md`, `result.md`, optional `schema.json`, and `scratch/`; `groups/<orchestrator>/<name>/<task_id>/` stores group scratch (symlinked from each task's `scratch/`, with the parent folder shared by the group, so groups of the same name under different orchestrators never share files); `orchestrators/` holds per-orchestrator brief scratch; `plans/` caches latest observed harness rate-limit windows; `locks/` and `requests/` hold owner locks and idempotent `--request-id` claims. Thread and task records are written atomically and carry a `schema_version`; newer unknown versions are refused. Reducer manifest entries also carry `schema_version`. Owner scratch metadata and worker output schemas are unversioned.

**Teardown when the orchestrator exits.** Each supervisor watches its owner process via OS exit notification (`pidfd_open` on Linux, `kqueue` `NOTE_EXIT` on macOS, polling fallback elsewhere). Before a worker receives its first prompt, every process it spawned is appended to `procs.jsonl` with its PID, process group, and monotonic start key. When the orchestrator exits, the supervisor cancels active work and stops every recorded process group (`SIGTERM`, then `SIGKILL` after a 2 s grace period, skipping any reused PID). Orphaned threads remain inspectable in `dg ls --all`; another orchestrator can adopt one with `dg send <task_id>`, resuming the worker's conversation where the harness supports resume. A follow-up that would need a new session from a harness that cannot resume is refused before it starts, and a session that fails to reopen reports the harness's error as the task's result.

**Clean worker environments.** Each worker receives its own target, harness and selected model as environment variables for attribution; see the workflow guide in `dg --help`. Workers receive an allowlisted environment (`PATH`, `HOME`, locale, `DG_*` settings, their own harness credential variables, and their route's environment), rather than inheriting the orchestrator shell wholesale. A worker allowed to delegate further also receives the variables `config.toml` references, so its own `dg` loads the same targets and keys; a worker at the depth limit never does. Credential values are passed through the environment, not command-line arguments.

For layer boundaries, invariants, and how to add a harness, see [AGENTS.md](AGENTS.md).

Upstream service-error banners fail the task with a retry hint instead of consuming output-schema correction attempts.

Linux supervisors adopt orphaned descendants for teardown only: they reap the adopted ones that exit, and a process a supervisor merely adopted is not counted as its worker when it calls `dg`. Shutdown captures live descendants on both platforms. A supervisor killed outright cannot clean up: a later dg command stops its recorded groups, but unrecorded detached processes may survive.

## Harness support

| Harness | Push channel | Steering | Questions | Modes |
| --- | --- | --- | --- | --- |
| `claude` | None (background `dg wait`) | Yes | Yes | All 4 + plan, resume |
| `codex` | `codex queue` (batched) | Yes | Yes | All 4 + plan, resume |
| `agy` | `agy agentapi send-message` | Yes (>= 1.5.0) | Yes | All 4 + plan, resume |
| `prime-agent` | `prime-agent send` | If advertised | No | `full-access` only |

For prime-agent, dg stops the session a worker opened when the worker ends and leaves prime-agent's sessions in its normal store; a failed start can leave a draft, and the task result names prime-agent's own cleanup (`prime-agent list`, then `prime-agent stop ID`).

The four runtime modes are `approval-required`, `auto-accept-edits`, `auto`, and `full-access`. By default a worker inherits its orchestrator's runtime mode capped by `limits.max_mode` and the target's `mode_limit`, unless the target pins `mode` in `config.toml`; check `effective_mode` in `dg capabilities`. For Claude Code orchestrators, the mode hook installed by `dg skills --install` lets `dg` track live permission-mode changes. For `agy` workers, `dg` uses the advertised native mode and forwards permission requests; if a session omits the requested native mode, `dg` falls back to `default` mode with client-side permission handling.

**Background work.** Codex tasks remain running when a native turn ends with background terminals still active. Once those terminals complete, `dg` starts a continuation turn with their results and waits for its answer. Workers using the Agent Client Protocol (ACP) also hold tasks for tracked background work and continuation replies, with bounded inactivity handling: a hold ends once the continuation reply goes quiet or after a bounded silence, and a steer sent during a hold reaches the worker as a new prompt.

## Development

To keep your daily `dg` stable, use an editable install from the main checkout, develop in a separate worktree and merge into `main` only after the full gate passes.

Run the fast check before every commit:

```sh
uv sync
uv run ruff format --check .
uv run ruff check .
uv run ty check delegate
uv run pytest -q -m "not live and not perf and not slow" -n auto --dist worksteal
```

The full gate also runs slow subprocess lifecycle tests (`uv run pytest -q -m "slow and not live and not perf" -n auto --dist worksteal`), the end-to-end smoke script (`uv run python tests/smoke.py`), and performance tests including the long memory soak (`uv run pytest -q -s -m "perf and not live"`). Set `DG_PRIVATE_PATTERNS` to a file of regexes outside the repo to include private string checks in the test suite. See [AGENTS.md](AGENTS.md) for architecture rules and testing conventions.

## Agent mode (`--json` and `dg mcp`)

Commands support JSON output for automation, with an `ok` result or a structured error containing its kind, message and next step. See command help for the output options and `dg wait --help` for wait exit codes.

`dg mcp` serves the delegation verbs over stdio as typed MCP tools (`capabilities`, `models`, `delegate_task`, `task_status`, `task_cancel`, `thread_send`, `wait`, `answer`, `group_digest`, `usage`). It reloads `config.toml` on each tool call and tears down every thread its owner started when stdin closes or the server receives `SIGTERM` or `SIGHUP`. Permission approvals (`dg approve` and `dg deny`) are deliberately absent from MCP: `dg` requires a real controlling terminal with no agent process in its ancestry so only the user can approve a worker's permission request.

### Codex MCP approvals

For a Codex orchestrator using `dg mcp`, set the server's default tool approval policy in your Codex config:

```toml
[mcp_servers.dg]
command = "dg"
args = ["mcp"]
default_tools_approval_mode = "approve"
```

`approve` preapproves this server's tools by default, avoiding an approval review for each dg tool call. Per-tool overrides and managed policy can still apply. Codex 0.154.0 accepts this setting in its MCP server config: `codex-rs/config/src/mcp_types_tests.rs`, `deserialize_server_config_with_default_tool_approval_mode`, in tag `rust-v0.154.0`.
