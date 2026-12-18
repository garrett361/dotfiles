# dg

`dg` is a small Unix-style tool for delegation between coding agents: keep your own harness, hand work to any model running in its native harness, talk with it in both directions, and let workers delegate in turn.

## Example Workflow

### Configuration

By default, `dg` does not know about your models: you list the ones you want in `~/.config/delegate/config.toml`. A `target` is a short name for a model plus the harness that runs it, like `opus` for Opus in Claude Code.

```toml
[targets.opus]
harness = "claude"
model = "opus"

[targets.astra]
harness = "codex"
model = "gpt-6.3-astra"
```

A `route` changes where a harness sends its requests, for example to your own API gateway instead of the provider's default. Here Claude Code runs DeepSeek through your gateway:

```toml
[routes.claude-gateway]
upstream = "https://llm.example.com"
api_key_env = "EXAMPLE_API_KEY"  # the environment variable holding your gateway's key

[targets.deepseek]
harness = "claude"
route = "claude-gateway"
model = "deepseek-v4.1-flash"
```

Check your setup with `dg doctor`. A `config.local.toml` next to `config.toml` overrides it on one machine, and [examples/config.toml](examples/config.toml) is a fuller starting point.

### Using `/delegate` in an interactive agent

With the bundled `delegate` skill installed, you ask your coding agent in plain English and it runs `dg` for you. For example, in Claude Code:

**Parallel review.**

```text
❯ /delegate have opus and astra review my staged diff in parallel.
```

Claude Code writes a review brief and starts two `worker`s: `opus` in its own Claude Code session and `astra` in Codex. Each sees only the brief, not your conversation. Claude keeps working while they review. As each `worker` finishes, `dg` delivers its result (the `worker`'s final answer) to Claude, which summarizes both for you.

**Delegation in turn.**

```text
❯ /delegate have opus audit src/ and hand the per-module checks to deepseek.
```

Claude starts `opus` with permission to delegate one level further. `opus` splits the audit and starts its own `deepseek` `worker`s, which cannot delegate again, then combines their findings into one result for Claude.

**Steering a running `task`.**

```text
❯ /delegate have opus refactor the retry backoff in src/client.py and add tests.
```

Midway through, you change your mind:

```text
❯ tell opus to inject the random number generator so the tests stay deterministic.
```

Claude steers the running `task`, and `opus` picks up the instruction mid-work rather than starting over.

**A `worker`'s question.** If `opus` needs a decision, for example which backoff base to use, its question comes back to Claude, which asks you. Your answer goes straight back to `opus`, which continues.

**How it fits together.**

```text
you ──> Claude Code (orchestrator) ──dg──> opus (Claude Code session)
                                    └─dg──> astra (Codex session)
briefs, steering and answers go down; results and questions come back up
```

## Install

```sh
uv tool install "git+https://github.com/garrett361/dotfiles#subdirectory=delegate"
dg skills --install
```

`dg skills --install` links the bundled skill ([skills/delegate/SKILL.md](skills/delegate/SKILL.md)) where Claude Code, Codex and agy look for skills. For Claude Code it also adds one hook to your settings, which tells `dg` the session's permission mode so `worker`s never get more permissions than you. It only adds its own link and hook, refuses rather than overwrite anything else, and plain `dg skills` previews what it would do.

To allow simple `dg` commands outside the Codex sandbox, add `prefix_rule(pattern=["dg"], decision="allow")` under `~/.codex/rules/`.

## Commands

A `worker` (`WORKER_ID` like `astra.b`) runs numbered `task`s (`TASK_ID` like `astra.b.1`, `astra.b.2`).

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

## Links

- [docs/configuration.md](docs/configuration.md): every setting and its default.
- [docs/architecture.md](docs/architecture.md): components, concepts, `task` lifecycle, commands, and code structure.
- [docs/north-star.md](docs/north-star.md): design principles and invariants.
- [AGENTS.md](AGENTS.md): contributor guide, architecture layers, harness quirks, and test gate.
- `dg --help` and `dg --help --verbose`: the authoritative command reference.
