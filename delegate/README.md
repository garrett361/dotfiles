# dg

Delegate tasks from one terminal coding agent to worker agents across any mix of harnesses and models (Claude Code, Codex, agy, prime-agent).

`dg` is a thin CLI layer around the terminal harnesses you already run, with no web UI and no central daemon. Each worker runs in its own harness session with a self-contained brief and none of the orchestrator's history.

It adapts [T3 Code](https://github.com/pingdotgg/t3code)'s delegation model (MIT-licensed) for terminal agents.

## Usage

The core loop:

```sh
dg start TARGET          # start a worker with a self-contained brief; returns task ID immediately
dg wait [ID ...]         # collect the next result, question, approval, or notice
dg queue ID              # queue a follow-up task on the same thread (resumes after close or idle)
dg steer ID              # redirect a running task
dg answer ID             # reply to a worker's pending question
dg status ID             # inspect task status, pending requests, and result
dg cancel ID             # cancel one task, keeping queued follow-ups
dg close ID              # stop the worker and cancel running and queued tasks (thread stays resumable)
```

Run `dg --help` for the full command list, `dg --help --verbose` for the workflow guide, and `dg <command> --help --verbose` for flags and semantics. Pass `--json` for structured output.

## Examples

Start a task, steer it while it runs, and answer its question:

```sh
dg start coder --title "fix retry backoff" <<'EOF'
Update the retry backoff in src/client.py to cap at 30s and add a unit test.
Report the files changed and test output.
EOF

echo "Keep jitter deterministic in tests by injecting the RNG." | dg steer a1b2

dg wait

dg answer a1b2 --option "Use exponential base 2"
```

Fan a review out to two targets with a shared group and output schema:

```sh
dg start reviewer reader --group pr-review --title "review diff" \
    --output-schema review-schema.json --brief-file review-brief.md

dg wait --group pr-review --all --fields verdict,risk_count
```

## Install

```sh
uv tool install --editable /path/to/dotfiles/delegate
```

On shared home directories spanning x86 and ARM nodes, isolate by architecture:

```sh
arch=$(uname -m)
UV_TOOL_DIR=~/.local/share/uv/tools-$arch UV_TOOL_BIN_DIR=~/.local/bin/$arch \
    uv tool install --editable /path/to/dotfiles/delegate
```

Install the bundled Agent Skill ([skills/delegate/SKILL.md](skills/delegate/SKILL.md)) and orchestrator hooks once (`dg skills` previews without writing):

```sh
dg skills --install
```

## Configure

Targets, routes, harness defaults, and limits live in `config.toml` under `${XDG_CONFIG_HOME:-~/.config}/delegate/`, `DG_CONFIG_DIR`, or `dg --config-dir DIR` (flag wins). An optional `config.local.toml` in the same folder is deep-merged over `config.toml` for per-host overrides.

Start from [examples/config.toml](examples/config.toml):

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

Keep secrets out of `config.toml`: string values and table keys expand `$NAME` in memory, and API keys use `key_env` to name an environment variable. Validate with `dg config check` and verify binaries, logins, routes, and sandboxes with `dg doctor`.

## Links

- [docs/architecture.md](docs/architecture.md): components, concepts, task lifecycle, commands, and code structure.
- [docs/north-star.md](docs/north-star.md): design principles and invariants we keep.
- [AGENTS.md](AGENTS.md): contributor guide, architecture layers, harness quirks, and test gate.
- `dg --help` and `dg --help --verbose`: authoritative CLI reference.
