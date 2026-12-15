# dg

`dg` lets a coding agent (the orchestrator) hand work to other agent programs and models (the workers), steer them, receive their results and questions, and stop them all when the orchestrator exits. It follows T3 Code's delegation model. Work in progress: the commands run, but only a scripted test harness is wired in so far.

## Install

Editable, with per-architecture paths so x86 and ARM nodes sharing one home do not collide:

```sh
arch=$(uname -m)
UV_TOOL_DIR=~/.local/share/uv-tools-$arch UV_TOOL_BIN_DIR=~/.local/bin/$arch \
    uv tool install --editable /path/to/dotfiles/delegate
```

### Agent skills

Run `dg skills --install` once to install the bundled delegate skill and orchestrator hooks. Run `dg skills --help` for destinations, overrides and the remaining setup steps. The skill points agents to the CLI workflow guide.

## Configure

Your targets, routes and limits live in `config.toml` in the config folder: `${XDG_CONFIG_HOME:-~/.config}/delegate/`, or `DG_CONFIG_DIR`, or `dg --config-dir DIR`. The folder may hold other notes for agents; `dg capabilities` prints its path. Start from [examples/config.toml](examples/config.toml). The file may be checked in and symlinked, so keep private values out of it. Every string value and every table key may be a `$NAME` or `${NAME}` reference to an environment variable, expanded only in memory. Keys appear only as `key_env` fields, whose value is a variable name or a reference that expands to one. A target, route or harness entry that uses an unset variable is unavailable on that machine (so is a target or harness entry on an unavailable route), while the rest of the config loads; an unset variable anywhere else refuses the config. A value that expands to something that looks like a credential is refused, as is any field named like a key, token, secret, password, auth or cookie.

Working on the package: see [AGENTS.md](AGENTS.md).

## Codex MCP approvals

For a Codex orchestrator using `dg mcp`, set the server's default tool approval policy in your Codex config:

```toml
[mcp_servers.dg]
command = "dg"
args = ["mcp"]
default_tools_approval_mode = "approve"
```

`approve` preapproves this server's tools by default, avoiding an approval review for each dg tool call. Per-tool overrides and managed policy can still apply. Codex 0.154.0 accepts this setting in its MCP server config: `codex-rs/config/src/mcp_types_tests.rs`, `deserialize_server_config_with_default_tool_approval_mode`, in tag `rust-v0.154.0`.
