# dg

`dg` lets a terminal coding agent hand work to other agents and models in parallel, steer them mid-run, answer their questions, and collect their results while it keeps working.

`dg` has no web UI and no central daemon. Each `worker` runs in its own harness session (Claude Code, Codex, agy) with a self-contained brief and none of the caller's history. It adapts [T3 Code](https://github.com/pingdotgg/t3code)'s delegation model (MIT-licensed) for terminal agents.

## Examples

### Minimal config

Name each `target` after its model; roles live in briefs, not `target`s:

```toml
[limits]
max_depth = 2

[routes.example]
kind = "proxy"
upstream = "https://llm.example.com/v1"
key_env = "EXAMPLE_API_KEY"
models = { "gemini-2.5-pro" = "gemini-2.5-pro", "gemini-2.5-flash" = "example-org/open-model" }

[targets.opus]
harness = "claude"
model = "opus"

[targets.gemini]
harness = "agy"
route = "example"
model = "gemini-2.5-pro"

[targets.open]
harness = "agy"
route = "example"
model = "gemini-2.5-flash"
```

### Using `/delegate` in an interactive agent

With the bundled `/delegate` skill installed, you ask your coding agent in plain English and it runs `dg` (which prints headerless TSV records) for you.

Parallel review fan-out to two `target`s:

> You: `/delegate` have `opus` and `gemini` review my staged diff in parallel.

The agent pipes a review brief to `dg start opus gemini --group pr-review`:

```text
opus.b.1	opus	starting	push	1	2
gemini.c.1	gemini	starting	push	1	2
```

Then it collects both results with `dg wait --group pr-review --all`:

```text
result	opus.b.1	completed	\N	\N	/home/user/.local/state/delegate/tasks/b.1/result.txt
result	gemini.c.1	completed	\N	\N	/home/user/.local/state/delegate/tasks/c.1/result.txt
```

An overseer allowed one level of recursion that delegates to a cheaper `target`:

> You: `/delegate` have `opus` audit `src/` and fan out per-module checks to `open`.

The agent pipes the brief to `dg start opus --max-depth 2`, starting `opus.d` at depth 1 of 2. Inside `opus.d`, the overseer delegates module checks to `open` (depth 2 of 2, so `open.e` cannot delegate further) and writes the combined report to `result.txt`.

A long-running implementer steered mid-task:

> You: `/delegate` have `opus` refactor retry backoff in `src/client.py` and add tests.

The agent starts `opus.f.1`. While it runs, you redirect it:

> You: tell `opus.f` to inject the RNG so jitter stays deterministic in tests.

The agent pipes the update to `dg steer opus.f`:

```text
opus.f.1	steered
```

A `worker`'s question answered:

When `opus.f` asks a structured question, `dg wait` delivers a `question` record:

```text
question	opus.f.1	waiting	\N	req-1	/home/user/.local/state/delegate/tasks/f.1/views/4f8c2a9b1e7d0c3a5b6f8e9d1c2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a.json
```

> You: tell it to use exponential base 2.

The agent replies with `dg answer opus.f --request req-1 --option "Use exponential base 2"`:

```text
opus.f.1	running
```

### Manual commands

A `worker` (`WORKER_ID` like `neon.b`) runs numbered `task`s (`TASK_ID` like `neon.b.1`, `neon.b.2`). Run `dg <command> --help` for fields and options.

```sh
dg start TARGET          # launch one worker per target
dg wait [TASK_ID ...]    # collect the next ready event
dg queue WORKER_ID       # queue a follow-up task
dg steer WORKER_ID       # redirect the running task
dg answer WORKER_ID      # reply to a pending question
dg status TASK_ID        # inspect one task
dg cancel TASK_ID        # cancel one task
dg close WORKER_ID       # stop the worker
```

Follow a `worker` live in a tmux pane:

```sh
tmux split-window -h "dg watch WORKER_ID; read"
```

## Install

```sh
uv tool install --editable /path/to/dotfiles/delegate
```

Install the bundled Agent Skill ([skills/delegate/SKILL.md](skills/delegate/SKILL.md)) and orchestrator hooks once:

```sh
dg skills --install
```

To allow simple `dg` commands outside the Codex sandbox, add `prefix_rule(pattern=["dg"], decision="allow")` under `~/.codex/rules/`.

## Configure

`target`s, `route`s, and limits live in `~/.config/delegate/config.toml` (plus an optional per-host `config.local.toml`). Start from [examples/config.toml](examples/config.toml).

By default a `target` uses its harness's own login. A `route` sends it to another endpoint: a `direct` `route` points Claude or Codex at an endpoint speaking its native API, and a `proxy` `route` translates agy requests to OpenAI chat completions. Verify setup with `dg doctor`.

## Links

- [docs/architecture.md](docs/architecture.md): components, concepts, `task` lifecycle, commands, and code structure.
- [docs/north-star.md](docs/north-star.md): design principles and invariants.
- [AGENTS.md](AGENTS.md): contributor guide, architecture layers, harness quirks, and test gate.
- `dg --help` and `dg --help --verbose`: the authoritative command reference.
