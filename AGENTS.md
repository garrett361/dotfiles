# AGENTS.md

Personal dotfiles repo (macOS + Linux): Neovim (Lua), zsh/bash, CLI tools.

**IMPORTANT**: This repo is public on GitHub. Always verify no API keys or secrets are committed.

## Setup

`./get_deps.sh` installs dependencies; `./install.sh` symlinks into `$HOME`.

## Neovim

- LSP: `lua/user/lsp/init.lua` (lua_ls, clangd, ruff, ty, tinymist), all five configured natively
  and listed explicitly in `vim.lsp.enable`. **nvim-lspconfig and all of mason are deliberately
  absent**: lspconfig shipped ~400 server configs that `automatic_enable` could start unasked, and
  mason only existed to install binaries. `get_deps.sh` now pins the six mason used to own (the five
  servers plus `stylua`), so they resolve through `PATH` and an activated venv's `ruff`/`ty` wins,
  which mason's PATH prepend used to prevent. It does **not** cover every tool the config names:
  `prettier`, `mypy`, `isort` and `black` are installed nowhere and `typstyle` comes from cargo.
  clangd is absent on aarch64 Linux and tinymist on all Linux, and since `PATH` now comes only from
  `.zprofile`/`.profile`, nvim launched outside a login shell finds no servers. A startup notify
  names any of those six that are missing, skipping the two platforms cannot have.
  `lua/plugins/lsp.lua` is a bare loader with no plugin spec; it stays under
  `plugins/` because nvim_min symlinks that directory per file. Every server must declare
  `filetypes`, since a config without it attaches to every buffer. Completion capabilities are
  **not** set here: blink.cmp's own `plugin/` file registers its delta via `vim.lsp.config("*")`,
  which nvim merges under every server. rust-analyzer is started by rustaceanvim via
  `vim.g.rustaceanvim` rather than `vim.lsp.enable`, but it still picks up that `"*"` block, so
  blink affects Rust too.
- Completion is blink.cmp (`lua/plugins/blink_cmp.lua`), pinned to `1.*` because `main` is an
  unstable v2 and the prebuilt Rust matcher is only downloaded on release tags. It replaced eight
  nvim-cmp plugins; only settings that diverge from a blink default live in that file.
- Formatting is conform.nvim via `<leader>cf`, and via `<leader>w`/`<leader>W` when `FORMAT_NVIM=1`.
  There is no `BufWritePre` hook, so plain `:w` never formats.
- `.config/nvim/local_plugins/` holds vendored third-party plugins, loaded by a lazy `dir =` spec
  instead of being fetched from GitHub.
- `NVIM_APPNAME=nvim_min` uses `.config/nvim_min/`, which symlinks most of `.config/nvim/`.

## Shell

In login shells `.zprofile`/`.profile` run before `.commonrc`, which `.bashrc` and `.zshrc` source.
PATH and toolchain env belong in the profiles; `.commonrc` covers interactive shells. `RUSTUP_HOME`
and `~/.localrc` are handled in both on purpose, since neither alone reaches every shell type;
`~/.localrc` is sourced twice in login shells as a result, so it must stay idempotent. `.zprofile`
and `.profile` share their login-time setup via `.commonprofile`, which sources an optional
`~/.localrc` for machine-local settings (never symlinked by `install.sh`, like `.secrets`).

On hosts where `.local/scripts/tmux-slurm-shell` is installed, `prefix+c` is rebound to it: it
offers a shell on the tmux host or inside a running slurm allocation. Nothing else in tmux is
intercepted, and `default-command` is deliberately left unset, since it would apply to every pane
created without an explicit command and close them all if the script were ever missing.

`gc` and the clone helpers live in `.git_fns.sh`, sourced from `$DOTFILES` rather than a `$HOME`
symlink like `.slurm_fns.sh`, and so not linked by `install.sh`: `~/.commonrc` is itself a symlink,
so a `git pull` would otherwise drop `gc` from every shell until `install.sh` reran.

`clone_pi_repos.sh` and `clone_forked_repos.sh` at the repo root consume it, are run by full path,
and grow by adding a name to their `REPOS` array. The first gives each PrimeIntellect-ai repo a
detached clone plus a `<repo>-main` worktree holding `main`, the `git tree` stack root; a root
needs no registration, only a worktree and `branch.main.remote`.

`a` runs `.local/scripts/agy-prime/agy-prime`: Antigravity's CLI (`agy`) on Prime Inference, with
no Google account. `agy` speaks only Gemini's `generateContent` API, so the launcher first runs
`gemini_shim.py ensure`, which keeps a localhost translator to Prime's OpenAI-format API running and
restarts it when its source, Prime key, team or `AGY_PRIME_DUMP_DIR` changes. `modelProvider` goes
to `agy` through `--settings`, which is never saved. `agy` also gets
`--dangerously-skip-permissions`, matching dg's full-access agy targets: API-key sessions offer no
auto mode, so every tool call would otherwise prompt. Key and log: `~/.local/state/agy-prime/`.

## Skills

`agents_global/skills/` is the one skill tree for Claude Code, Codex and prime-agent. Claude reads
only `~/.claude/skills`, so `install.sh` links it there as well as into `~/.agents/skills`.
`claude_global/skills/` holds only skills that need something Claude-specific.

When a change alters how a machine is set up (`get_deps.sh`, `install.sh`, the clone scripts, git
credentials or `PATH`), update `agents_global/skills/dotfiles/setup.md` in the same commit.

## Conventions

- Lua: `stylua`, 100 col, tabs (stylua's default; `.stylua.toml` sets only width). Use `prequire()`
  for plugin requires. New modules return an `M` table.
- Python: `ruff format`, `mypy`. Type hints required.
- Leader `<Space>`; LSP prefix `<leader>c`; git prefix `<leader>a`.
