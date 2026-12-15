# dg

`dg` lets a coding agent (the orchestrator) hand work to other agent programs and models (the workers), steer them, receive their results and questions, and stop them all when the orchestrator exits. It follows T3 Code's delegation model. Work in progress: the commands are not built yet.

## Install

Editable, with per-architecture paths so x86 and ARM nodes sharing one home do not collide:

```sh
arch=$(uname -m)
UV_TOOL_DIR=~/.local/share/uv-tools-$arch UV_TOOL_BIN_DIR=~/.local/bin/$arch \
    uv tool install --editable /path/to/dotfiles/delegate
```

## Configure

Your targets, routes and limits live in `~/.config/delegate/config.toml`, outside this repo. Start from [examples/config.toml](examples/config.toml). The config names environment variables and never holds a secret's value.

Working on the package: see [AGENTS.md](AGENTS.md).
