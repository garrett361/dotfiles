#!/bin/bash

# Every path below is relative to the repo, and some of them gate an rm, so anchor the cwd rather
# than trusting the caller's.
cd "$(dirname "$0")" || exit 1

# --force bypasses the nvim plugin-restore cache below, forcing both appnames to resync.
force=0
for arg in "$@"; do
	case "$arg" in
		-f | --force) force=1 ;;
	esac
done

if [ -d "$HOME/.config/delegate" ] && [ ! -L "$HOME/.config/delegate" ]; then
    echo "Refusing to replace existing directory: $HOME/.config/delegate; move it aside before installing" >&2
    exit 1
fi

python3 -I .githooks/private_strings.py check-path || exit 1
git config --local core.hooksPath .githooks || exit 1

mkdir -p ~/.claude
mkdir -p ~/.codex
mkdir -p ~/.prime/agent
mkdir -p ~/.gemini/antigravity-cli
mkdir -p ~/.gemini/config

# Clear the destination and link to an exact path; handing ln a destination directory is not
# portable. Real directories are left alone: they belong to other installers.
link_entry() {
	local src="$1" dest="$2"
	[ -e "$src" ] || return 0
	if [ -d "$dest" ] && [ ! -L "$dest" ]; then
		echo "Refusing to replace existing directory: $dest" >&2
		return 1
	fi
	rm -f "$dest"
	ln -sf "$src" "$dest"
}

# Drop links whose target no longer exists in the repo. link_entry below only overwrites paths it
# still creates, so removing a config dir here would otherwise leave a dangling link forever.
for localdir in ".local" ".config"; do
	for link in "$HOME/$localdir"/*; do
		[ -L "$link" ] && [ ! -e "$link" ] && rm -f "$link"
	done
done

# Link all config and script files to their expected locations.
for localdir in ".local" ".config"; do
	mkdir -p "$HOME/$localdir"
	for entry in "$(readlink -f "$localdir")"/*; do
		link_entry "$entry" "$HOME/$localdir/$(basename "$entry")"
	done
done

# Link a repo skills dir into a harness skills dir one entry at a time, never as a whole. A
# harness skills dir is a shared namespace that other installers also write into (`git tree skills
# --install`, `claude plugin init`); linking the repo dir itself would make this repo *be* that
# namespace, so their machine-specific output would land here as untracked files.
link_skills() {
	local src_dir="$1" dest_dir="$2" skilldir name
	[ -d "$src_dir" ] || return 0
	# The harness dir itself must be real, or the per-entry links below land inside the repo.
	[ -L "$dest_dir" ] && rm -f "$dest_dir"
	mkdir -p "$dest_dir"
	# Drop our own links left dangling by a renamed or removed skill; other installers' links stay.
	for entry in "$dest_dir"/*; do
		[ -L "$entry" ] && [ ! -e "$entry" ] || continue
		case "$(readlink "$entry")" in "$src_dir"/*) rm -f "$entry" ;; esac
	done
	for skilldir in "$src_dir"/*/; do
		[ -d "$skilldir" ] || continue
		name=$(basename "$skilldir")
		link_entry "$(readlink -f "$skilldir")" "$dest_dir/$name"
	done
}

# symlink the global claude dir to ~/.claude. Need distinguishing name (claude_global) because `.claude/` in dotfiles repo is interpreted as repo-specific claude settings.
# `skills` is skipped here and handled by link_skills, which keeps the harness dir real.
for entry in "$(readlink -f claude_global)"/*; do
	[ "$(basename "$entry")" = "skills" ] && continue
	link_entry "$entry" "${HOME}/.claude/$(basename "$entry")"
done

# A harness dir that is (or was) a link to one of these puts other installers' output in the repo.
# Repo skills are real directories, so a symlink here is always someone else's and safe to drop.
for repo_skills in claude_global/skills agents_global/skills; do
	for entry in "$repo_skills"/*; do
		[ -L "$entry" ] && rm -f "$entry"
	done
done

# Claude reads only ~/.claude/skills, so the shared tree is linked there as well as into
# ~/.agents/skills below. claude_global/skills holds only the Claude-only skills.
link_skills "$(readlink -f agents_global/skills)" "${HOME}/.claude/skills"
link_skills "$(readlink -f claude_global/skills)" "${HOME}/.claude/skills"

# Link repo-managed Codex globals without replacing Codex runtime state or system skills.
link_entry "$(readlink -f codex_global/AGENTS.md)" "${HOME}/.codex/AGENTS.md"

# Linked per file, never the directory: ~/.prime/agent is also prime-agent's runtime state
# (auth.json, sessions/) and this repo is public.
link_entry "$(readlink -f prime_agent_global/AGENTS.md)" "${HOME}/.prime/agent/AGENTS.md"

# Link repo-managed Antigravity (agy) globals
link_entry "$(readlink -f agy_global/settings.json)" "${HOME}/.gemini/antigravity-cli/settings.json"
link_entry "$(readlink -f agy_global/config.json)" "${HOME}/.gemini/config/config.json"

# ~/.agents/skills is the cross-tool location (Codex, prime-agent), hence agents_global rather
# than a Codex-specific name: nothing under it is Codex-only.
link_skills "$(readlink -f agents_global/skills)" "${HOME}/.agents/skills"

# Codex also reads $CODEX_HOME/skills, which it marks deprecated. Keep no repo-managed links there
# or every skill shows up twice. Anything else in that directory, notably Codex's own .system, is
# left alone.
dotfiles_root="$(pwd -P)"
for link in "${HOME}/.codex/skills"/*; do
	[ -L "$link" ] && [[ "$(readlink "$link")" == "$dotfiles_root"/* ]] && rm -f "$link"
done

for localfile in ".commonrc" ".commonprofile" ".vimrc" ".bashrc" ".zshrc" ".profile" ".bash_profile" ".zprofile" ".stylua.toml" ".rg" ".slurm_fns.sh" ".lsf_fns.sh"; do
	link_entry "$(readlink -f "$localfile")" "$HOME/$localfile"
done

# ~/.ssh stays machine-local (keys, known_hosts, host aliases), so link the one file the repo owns
# rather than the directory. sshd runs it for every session, the only hook that fires for
# `ssh host <cmd>` and `ssh -t host tmux attach`, which never source a profile.
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
link_entry "$(readlink -f .ssh/rc)" "$HOME/.ssh/rc"

# git-tree: install as uv tool (editable, auto-discovered by git as `git tree`) from the sibling
# repo cloned by get_deps.sh. --force keeps re-pointing deterministic; warn loudly if it's missing.
gt_src="$(cd "$(dirname "$0")/../git_tree" 2>/dev/null && pwd)"
if command -v uv &>/dev/null && [ -n "$gt_src" ]; then
    uv tool install -e "$gt_src" --force
elif command -v uv &>/dev/null; then
    echo "git_tree sibling missing at ../git_tree — run ./get_deps.sh first" >&2
fi

dg_src="$(cd "$(dirname "$0")/../delegate" 2>/dev/null && pwd)"
dg_arch=$(uname -m)
dg_tool_dir="$HOME/.local/share/uv/tools-$dg_arch"
dg_bin_dir="$HOME/.local/bin/$dg_arch"
if ! command -v uv &>/dev/null; then
    echo "uv not found; run ./get_deps.sh before installing delegate" >&2
    exit 1
elif [ -z "$dg_src" ]; then
    echo "delegate sibling missing at ../delegate (private to PrimeIntellect-ai); skipping dg" >&2
else
    UV_TOOL_DIR="$dg_tool_dir" UV_TOOL_BIN_DIR="$dg_bin_dir" \
        uv tool install --editable "$dg_src" --force || exit 1
    "$dg_bin_dir/dg" skills --install || exit 1
fi

# git-tree man page (makes `git tree --help` work via `man git-tree`). Absolute path: a fresh
# bootstrap may not have ~/.local/bin on PATH yet. Command is git_tree-owned; see ../git_tree/CLAUDE.md.
gt_bin="$HOME/.local/bin/git-tree"
[ -x "$gt_bin" ] && "$gt_bin" manpage --install &>/dev/null || true

# git-tree agent skills, linked into ~/.claude/skills and ~/.agents/skills. Command is
# git_tree-owned; see ../git_tree/AGENTS.md. stdout is noise on a bootstrap, but stderr is kept:
# the command refuses rather than overwrite a path it did not write, and a silent refusal would be
# indistinguishable from a successful install.
[ -x "$gt_bin" ] && "$gt_bin" skills --install >/dev/null || true

# Restore nvim plugin state from lazy-lock.json, skipping when a lock file's content hash
# matches its cache from the last successful restore. The cache lives outside the repo, since it's
# machine-local rather than dotfiles state.
nvim_bin="$HOME/.local/bin/$(uname -m)/nvim"
[ -x "$nvim_bin" ] || nvim_bin=$(command -v nvim)
if [ -x "$nvim_bin" ]; then
	hash_file() { sha256sum "$1" 2>/dev/null || shasum -a 256 "$1"; }
	cache_dir="$HOME/.cache/dotfiles"
	mkdir -p "$cache_dir"
	# A failed clone (e.g. no network) doesn't make headless nvim exit non-zero on its own, so
	# check lazy's own per-plugin install state instead of trusting $? from the restore command.
	# One line, `;`-separated: a raw newline in a `-c` argument is parsed as a second Ex command,
	# which would truncate the for loop mid-block.
	restore_check='local n=0; for _, p in pairs(require("lazy.core.config").plugins) do if not p._.installed then n = n + 1 end end; if n > 0 then vim.cmd("cquit! 1") end'
	for appname in nvim nvim_min; do
		[ -d "$HOME/.config/$appname" ] || continue
		lockfile="$HOME/.config/$appname/lazy-lock.json"
		cache_file="$cache_dir/nvim-restore-$appname.sha256"
		if [ -f "$lockfile" ] && [ "$force" -eq 0 ]; then
			current_hash=$(hash_file "$lockfile" | awk '{print $1}')
			[ "$(cat "$cache_file" 2>/dev/null)" = "$current_hash" ] && continue
		fi
		if NVIM_APPNAME="$appname" "$nvim_bin" --headless \
			-c "Lazy! restore" -c "lua $restore_check" -c "qa" </dev/null; then
			[ -f "$lockfile" ] && hash_file "$lockfile" | awk '{print $1}' >"$cache_file"
		fi
	done
else
	echo "nvim not found; skipping plugin restore (run ./get_deps.sh first)" >&2
fi

# Skipped when VS Code has never run, since ln cannot create the parent directory itself.
vscode_dir="$HOME/Library/Application Support/Code/User"
if [ "$(uname -s)" = "Darwin" ] && [ -d "$vscode_dir" ]; then
	link_entry "$(readlink -f settings.json)" "$vscode_dir/settings.json"
fi
