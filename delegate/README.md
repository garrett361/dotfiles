# dg

Delegate tasks from one terminal coding agent to worker agents across any mix of harnesses and models (Claude Code, Codex, agy, prime-agent).

`dg` is a thin CLI layer around the terminal harnesses you already run, with no web UI and no central daemon. Each worker runs in its own harness session with a self-contained brief and none of the orchestrator's history.

It adapts [T3 Code](https://github.com/pingdotgg/t3code)'s delegation model (MIT-licensed) for terminal agents.

## Usage

`TARGET` names a `target`, an entry in your config: a harness, a model and their settings. Names must be nonempty and printable, with no whitespace or leading hyphen. `dg start` and `dg queue` return a `TASK_ID` such as `neon.b.1`. Its `WORKER_ID` is `neon.b`, and its next `task` is `neon.b.2`.

```sh
dg start TARGET          # start a worker with a self-contained brief
dg wait [TASK_ID ...]    # collect the next result, question, approval, or notice
dg queue WORKER_ID       # queue a follow-up task on the same worker
dg steer WORKER_ID       # redirect a running task
dg answer WORKER_ID      # reply to a worker's pending question
dg status TASK_ID        # inspect task status, pending requests, and result
dg cancel TASK_ID        # cancel one task, keeping queued follow-ups
dg close WORKER_ID       # stop the worker and cancel running and queued tasks
```

`dg gc threads` protects incomplete `task` folders for 60 seconds. Proxy startup contention returns `route_starting`.

Drain running `worker`s before upgrading from control protocol 9. Protocol 10 sends `dg wait` field selections to the supervisor so it can publish projections before marking results read.

Commands write headerless TSV or JSON Lines. Read each command's ordered fields in its help. Receipts and observations go to stdout, refusals to stderr. Pushes use the same TSV as `dg wait`. Read results and reports at the returned paths. Only `dg messages` prints message text inline.

## Examples

A completed `task` in the default state directory might return this record from `dg wait` or `dg status`:

```text
result	neon.b.1	completed	\N	\N	/home/user/.local/state/delegate/tasks/b.1/result.txt
```

Watch a `worker` in a new tmux pane:

```sh
tmux split-window -h "dg watch WORKER_ID; read"
```

Start a task, steer it while it runs, and answer its question (Codex `worker`s cannot ask structured questions):

```sh
dg start coder --title "fix retry backoff" <<'EOF'
Update the retry backoff in src/client.py to cap at 30s and add a unit test.
Report the files changed and test output.
EOF

echo "Keep jitter deterministic in tests by injecting the RNG." | dg steer coder.b

dg wait

dg answer coder.b --option "Use exponential base 2"
```

Fan a review out to two `target`s with a shared `group` and output schema:

```sh
dg start coder reviewer --group pr-review --title "review diff" \
    --output-schema review-schema.json --brief-file review-brief.md

dg wait --group pr-review --all --fields verdict,risk_count
```

## Install

```sh
uv tool install --editable /path/to/dotfiles/delegate
```

Preview with `dg skills`, then install the bundled Agent Skill ([skills/delegate/SKILL.md](skills/delegate/SKILL.md)) and orchestrator hooks once:

```sh
dg skills --install
```

To allow simple `dg` commands outside the Codex sandbox, add `prefix_rule(pattern=["dg"], decision="allow")` under `~/.codex/rules/`. Managed policy can still restrict them.

## Configure

`target`s, `route`s, and limits live in `~/.config/delegate/config.toml` (override with `DG_CONFIG_DIR`, `--config-dir`, or a per-host `config.local.toml`).

Start from [examples/config.toml](examples/config.toml):

```toml
[limits]
max_permissions = "auto"
unknown_parent_permissions = "auto"
max_depth = 1

[targets.coder]
harness = "claude"
model = "opus"
note = "careful implementation and refactors"

[targets.reviewer]
harness = "codex"
model = "gpt-5"
effort = "high"
note = "reviews and second opinions"
```

By default a `target` reaches its model through the harness's own login. A `route` sends it somewhere else, and a `target` names one with `route = "NAME"`. A `direct` `route` points codex or claude at another endpoint that speaks their API (Responses or Messages), with its own key and headers. A `proxy` `route` translates agy's Gemini requests to OpenAI chat completions. dg shares it only across matching configurations and credentials, starts it on demand and stops it when the last `worker` closes.

Use `$NAME` or `key_env` instead of raw secrets. Check config, binaries, logins, `route`s, and sandboxes with `dg doctor`. Its verbose help covers pricing, timeouts and private metrics.

## Links

- [docs/architecture.md](docs/architecture.md): components, concepts, task lifecycle, commands, and code structure.
- [docs/north-star.md](docs/north-star.md): design principles and invariants we keep.
- [AGENTS.md](AGENTS.md): contributor guide, architecture layers, harness quirks, and test gate.
- `dg --help` and `dg --help --verbose`: the authoritative command reference.
