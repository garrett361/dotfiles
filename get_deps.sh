#!/bin/bash

os=$(uname -s)
arch=$(uname -m)

force=0
for arg in "$@"; do
    case "$arg" in
        -f|--force) force=1 ;;
    esac
done

# git_tree: cascading-rebase CLI, its own repo cloned parallel to dotfiles.
# Clone only if missing, never rm -rf (it's an active dev checkout).
gt_dir="$(cd "$(dirname "$0")/.." && pwd)/git_tree"
[ -d "$gt_dir/.git" ] || git clone git@github.com:garrett361/git_tree.git "$gt_dir"

# delegate: the dg CLI, its own repo cloned parallel to dotfiles, same rules as git_tree.
dg_dir="$(cd "$(dirname "$0")/.." && pwd)/delegate"
[ -d "$dg_dir/.git" ] || git clone git@github.com:PrimeIntellect-ai/delegate.git "$dg_dir"

# Arch-specific bin dir so x86 and ARM installs don't collide on a shared home
bin_dir=$HOME/.local/bin/$arch

mkdir -p "$bin_dir"


# fzf: clone to arch-specific dir; --bin skips generating ~/.fzf.bash/zsh (we source directly)
if [ "$force" -eq 1 ] || [ ! -d "$HOME/.fzf-$arch" ]; then
    rm -rf "$HOME/.fzf-$arch"
    git clone --depth 1 https://github.com/junegunn/fzf.git "$HOME/.fzf-$arch"
fi
"$HOME/.fzf-$arch/install" --bin

# Claude Code
# The wipe is Linux-only. There this path is just staging: the binary is re-homed to
# claude-$arch below and ~/.local/bin/claude is deleted, so clearing it costs nothing and is what
# forces the arch-correct copy (the claude `install` subcommand skips copying when the version
# already exists). On macOS this path is the live install and the symlink on PATH points into it,
# so wiping before the download would leave no claude at all if the download failed.
if [ "$os" = Linux ]; then
    rm -f "$HOME/.local/share/claude/versions"/*
fi
curl -fsSL https://claude.ai/install.sh | bash
if [ "$os" = Linux ]; then
    if [ -L "$HOME/.local/bin/claude" ]; then
        claude_real=$(readlink -f "$HOME/.local/bin/claude")
        version=$(basename "$claude_real")
        mkdir -p "$HOME/.local/share/claude-$arch/versions"
        cp "$claude_real" "$HOME/.local/share/claude-$arch/versions/$version"
        ln -sf "$HOME/.local/share/claude-$arch/versions/$version" "$bin_dir/claude"
    elif [ -e "$HOME/.local/bin/claude" ]; then
        mv "$HOME/.local/bin/claude" "$bin_dir/claude"
    fi
    rm -f "$HOME/.local/bin/claude"
fi

# prime-agent. Arch-suffixed install dir and bin dir, like claude above, so x86 and ARM don't
# collide on a shared home. PATH is prepended so the installer sees its bin dir already there and
# skips the `export PATH` line it would otherwise append to ~/.zshrc, a symlink into this repo.
curl --proto '=https' --proto-redir '=https' -fsSL \
    https://app.primeintellect.ai/prime-agent/install.sh \
    | PATH="$bin_dir:$PATH" \
        PRIME_AGENT_INSTALL_DIR="$HOME/.local/share/prime-agent-$arch" \
        PRIME_AGENT_BIN_DIR="$bin_dir" \
        PRIME_AGENT_INSTALLER_NONINTERACTIVE=1 \
        PRIME_AGENT_INSTALLER_PLAIN=1 \
        PRIME_AGENT_BOOTSTRAP_KERNEL_ON_INSTALL=0 \
        sh

# Antigravity CLI (agy), run through .local/scripts/agy-prime. Its install.sh ends with `agy
# install`, which appends to ~/.zshrc and purges aliases, so fetch and verify the release it would
# have fetched instead. agy updates itself in place after this.
case "$arch" in
    x86_64) agy_platform="$(echo "$os" | tr '[:upper:]' '[:lower:]')_amd64" ;;
    *) agy_platform="$(echo "$os" | tr '[:upper:]' '[:lower:]')_arm64" ;;
esac
agy_manifest=$(curl -fsSL \
    "https://antigravity-cli-auto-updater-974169037036.us-central1.run.app/manifests/$agy_platform.json")
agy_url=$(sed -n 's/.*"url"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' <<<"$agy_manifest")
agy_sha512=$(sed -n 's/.*"sha512"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' <<<"$agy_manifest")
if [ "$os" = Darwin ]; then agy_sum="shasum -a 512"; else agy_sum=sha512sum; fi
rm -rf "$bin_dir/agy.tmp"
if ! { mkdir -p "$bin_dir/agy.tmp" \
    && curl -fsSL -o "$bin_dir/agy.tmp/agy.tar.gz" "$agy_url" \
    && [ "$($agy_sum "$bin_dir/agy.tmp/agy.tar.gz" | cut -d' ' -f1)" = "$agy_sha512" ] \
    && tar -xzf "$bin_dir/agy.tmp/agy.tar.gz" -C "$bin_dir/agy.tmp" antigravity \
    && mv "$bin_dir/agy.tmp/antigravity" "$bin_dir/agy"; }; then
    echo "agy: download or checksum failed, left $bin_dir/agy as it was" >&2
fi
rm -rf "$bin_dir/agy.tmp"

# uv
if [ "$os" = Linux ]; then
    curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR="$bin_dir" UV_NO_MODIFY_PATH=1 sh
else
    curl -LsSf https://astral.sh/uv/install.sh | UV_NO_MODIFY_PATH=1 sh
fi

# prime CLI. Arch-suffixed uv tool and bin dirs, like dg in install.sh. PATH is prepended because a
# fresh bootstrap has not put uv's install dir on PATH yet.
PATH="$bin_dir:$HOME/.local/bin:$PATH" UV_TOOL_DIR="$HOME/.local/share/uv/tools-$arch" \
    UV_TOOL_BIN_DIR="$bin_dir" uv tool install --upgrade prime

# Rust toolchain. RUSTUP_HOME has to be set here rather than inherited: .commonrc exports it,
# but get_deps.sh runs before install.sh has symlinked .commonrc into $HOME, so on a fresh
# machine the toolchain would land in ~/.rustup while every later shell looks in
# ~/.rustup-$arch and reports "no default toolchain".
export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup-$arch}"
# Same for CARGO_HOME, which the profiles already expect to be arch-suffixed but nothing ever set,
# so ~/.cargo/bin (rustup's shims plus anything cargo-installed) was shared across arches. Only
# rustup-init populates CARGO_HOME, so on a machine that already has rustup this is inert and no
# migration happens: the profiles keep resolving to the existing ~/.cargo.
export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo-$arch}"
if ! command -v rustup &>/dev/null; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
    # The profiles stay authoritative for PATH, so source the env file to use rustup below.
    . "$CARGO_HOME/env"
fi
rustup default stable
# rustfmt is in the default profile but not --profile minimal, and conform runs it directly.
rustup component add rust-analyzer clippy rustfmt

# Pinned binaries installed identically on macOS and Linux, so the two can't drift. brew is
# reserved for GUI apps and tools with no Linux counterpart here.
NVIM_VERSION="0.12.6"
CLANGD_VERSION="23.1.0"
LUA_LS_VERSION="3.19.2"
RUFF_VERSION="0.17.3"
TY_VERSION="0.0.95"
STYLUA_VERSION="2.6.0"
TINYMIST_VERSION="0.15.10"
CODELLDB_VERSION="1.12.3"
TREE_SITTER_VERSION="0.27.1"
STARSHIP_VERSION="1.27.0"
RG_VERSION="15.2.0"
DELTA_VERSION="0.20.1"
BAT_VERSION="0.26.1"
FD_VERSION="10.5.0"
GH_VERSION="2.103.3"
GIT_LFS_VERSION="3.8.1"
JQ_VERSION="1.8.2"
KUBECTL_VERSION="1.38.0"

pinned_ok=1
case "$os-$arch" in
    Darwin-arm64)
        NVIM="nvim-macos-arm64"
        # Universal binary, so this one asset also covers Intel macs if an arm is ever added.
        CLANGD_ASSET="clangd-mac-${CLANGD_VERSION}.zip"
        LUA_LS_ASSET="lua-language-server-${LUA_LS_VERSION}-darwin-arm64.tar.gz"
        RUFF_ASSET="ruff-aarch64-apple-darwin.tar.gz"
        TY_ASSET="ty-aarch64-apple-darwin.tar.gz"
        STYLUA_ASSET="stylua-macos-aarch64.zip"
        TINYMIST_ASSET="tinymist-aarch64-apple-darwin.tar.gz"
        CODELLDB_ASSET="codelldb-darwin-arm64.vsix"
        TREE_SITTER_ASSET="tree-sitter-macos-arm64.gz"
        STARSHIP_ASSET="starship-aarch64-apple-darwin.tar.gz"
        RG="ripgrep-${RG_VERSION}-aarch64-apple-darwin"
        DELTA="delta-${DELTA_VERSION}-aarch64-apple-darwin"
        BAT="bat-v${BAT_VERSION}-aarch64-apple-darwin"
        FD="fd-v${FD_VERSION}-aarch64-apple-darwin"
        CODEX_ASSET="codex-package-aarch64-apple-darwin.tar.gz"
        GH_ASSET="gh_${GH_VERSION}_macOS_arm64.zip"
        GIT_LFS_ASSET="git-lfs-darwin-arm64-v${GIT_LFS_VERSION}.zip"
        JQ_ASSET="jq-macos-arm64"
        KUBECTL_ASSET="darwin/arm64"
        ;;
    Linux-x86_64)
        NVIM="nvim-linux-x86_64"
        CLANGD_ASSET="clangd-linux-${CLANGD_VERSION}.zip"
        # LuaLS ships glibc-only builds, so unlike the three below it stays exposed to old distros.
        LUA_LS_ASSET="lua-language-server-${LUA_LS_VERSION}-linux-x64.tar.gz"
        # musl for ruff/ty/stylua: stylua's gnu builds need GLIBC_2.34, which rules out RHEL 8/9,
        # Ubuntu 20.04 and Debian 11.
        RUFF_ASSET="ruff-x86_64-unknown-linux-musl.tar.gz"
        TY_ASSET="ty-x86_64-unknown-linux-musl.tar.gz"
        STYLUA_ASSET="stylua-linux-x86_64-musl.zip"
        # No TINYMIST_ASSET: typst is only used on macOS.
        CODELLDB_ASSET="codelldb-linux-x64.vsix"
        TREE_SITTER_ASSET="tree-sitter-linux-x64.gz"
        STARSHIP_ASSET="starship-x86_64-unknown-linux-gnu.tar.gz"
        RG="ripgrep-${RG_VERSION}-x86_64-unknown-linux-musl"
        DELTA="delta-${DELTA_VERSION}-x86_64-unknown-linux-musl"
        BAT="bat-v${BAT_VERSION}-x86_64-unknown-linux-musl"
        FD="fd-v${FD_VERSION}-x86_64-unknown-linux-musl"
        CODEX_ASSET="codex-package-x86_64-unknown-linux-musl.tar.gz"
        GH_ASSET="gh_${GH_VERSION}_linux_amd64.tar.gz"
        GIT_LFS_ASSET="git-lfs-linux-amd64-v${GIT_LFS_VERSION}.tar.gz"
        JQ_ASSET="jq-linux-amd64"
        KUBECTL_ASSET="linux/amd64"
        ;;
    Linux-aarch64)
        NVIM="nvim-linux-arm64"
        # No CLANGD_ASSET: upstream ships no aarch64 Linux build (clangd#514 is open since 2020),
        # so these machines get no C/C++ LSP. Mason could not serve them either.
        LUA_LS_ASSET="lua-language-server-${LUA_LS_VERSION}-linux-arm64.tar.gz"
        RUFF_ASSET="ruff-aarch64-unknown-linux-musl.tar.gz"
        TY_ASSET="ty-aarch64-unknown-linux-musl.tar.gz"
        STYLUA_ASSET="stylua-linux-aarch64-musl.zip"
        # No TINYMIST_ASSET: typst is only used on macOS.
        CODELLDB_ASSET="codelldb-linux-arm64.vsix"
        TREE_SITTER_ASSET="tree-sitter-linux-arm64.gz"
        STARSHIP_ASSET="starship-aarch64-unknown-linux-musl.tar.gz"
        RG="ripgrep-${RG_VERSION}-aarch64-unknown-linux-gnu"
        DELTA="delta-${DELTA_VERSION}-aarch64-unknown-linux-gnu"
        BAT="bat-v${BAT_VERSION}-aarch64-unknown-linux-musl"
        FD="fd-v${FD_VERSION}-aarch64-unknown-linux-musl"
        CODEX_ASSET="codex-package-aarch64-unknown-linux-musl.tar.gz"
        GH_ASSET="gh_${GH_VERSION}_linux_arm64.tar.gz"
        GIT_LFS_ASSET="git-lfs-linux-arm64-v${GIT_LFS_VERSION}.tar.gz"
        JQ_ASSET="jq-linux-arm64"
        KUBECTL_ASSET="linux/arm64"
        ;;
    *)
        # Warn rather than exit: fzf, uv, claude and the brew branch still work.
        echo "No pinned binaries for $os-$arch; skipping pinned installs" >&2
        pinned_ok=0
        ;;
esac

cd "$bin_dir" || exit 1

have_unzip=0
command -v unzip &>/dev/null && have_unzip=1
skipped=""
# Sweep staging dirs from an interrupted run. Each install clears its own before extracting, but
# only when it enters its version guard, so a leftover would otherwise sit there (368 MB, for
# clangd) until the next version bump. Restore first: a run interrupted mid-swap leaves the previous
# install at <tool>.tmp/old, and sweeping that away before the retry would lose it if the retry
# also failed.
for staged in "$bin_dir"/*.tmp; do
    if [ -d "$staged/old" ] && [ ! -e "${staged%.tmp}" ]; then
        mv "$staged/old" "${staged%.tmp}"
    fi
done
rm -rf "$bin_dir"/*.tmp

# Upstream is inconsistent about wrapping the payload in a top-level dir, and clangd stamps the
# version into that dir's name, so detect it instead of passing a flag. Called in a subshell.
single_dir() {
    set -- "$1"/*
    if [ $# -eq 1 ] && [ -d "$1" ]; then echo "$1"; else echo "${1%/*}"; fi
}

# One installer for every pinned release. Upstream ships several archive shapes, so the per-tool
# facts are the URL, where the primary executable sits inside the archive, whether it needs a
# wrapper instead of a symlink, and any companion executable installed from the same archive.
#
#   install_pinned <name> <version> <url> [path-to-exe-inside-archive] [wrapper] [companion-exe]
#
# The guard is the executable itself rather than its directory, so any half-finished state (partial
# rm, interrupted extract) is retried by the next ordinary run instead of needing --force.
install_pinned() {
    local name=$1 version=$2 url=$3 exe=${4:-$1} wrapper=${5:-} companion=${6:-}
    local dir="$name-$version" tmp="$name-$version.tmp" asset="${url##*/}" src
    case "$asset" in
        *.zip | *.vsix)
            if [ "$have_unzip" -eq 0 ]; then
                echo "$name: unzip not found, skipping" >&2
                skipped="$skipped $name"
                return
            fi
            ;;
    esac
    if [ "$force" -eq 1 ] || [ "$version" = latest ] || [ ! -x "$dir/$exe" ] || \
        { [ -n "$companion" ] && [ ! -x "$dir/$companion" ]; }; then
        rm -rf "$tmp"
        # One && chain, including the swap: a failed rm or mv has to reach the else arm, or the
        # prune below would still run and delete what it just staged. The archive downloads inside
        # $tmp so one rm clears it too, and no half-finished tarball is left on PATH. The old copy
        # is renamed aside rather than deleted, so the failure arm can put it back.
        # </dev/null: unzip's write-error prompt must fail rather than hang the script.
        if mkdir -p "$tmp/x" \
            && curl -fL -o "$tmp/$asset" "$url" \
            && case "$asset" in
                *.tar.gz) tar -xzf "$tmp/$asset" -C "$tmp/x" ;;
                *.zip | *.vsix) unzip -q "$tmp/$asset" -d "$tmp/x" </dev/null ;;
                *.gz) gunzip -c "$tmp/$asset" >"$tmp/x/$exe" ;;
                # No extension at all means upstream ships the bare executable (jq does).
                # Anything with an extension we do not handle is still an error.
                *.*) echo "$name: unhandled archive type $asset" >&2; false ;;
                *) mv "$tmp/$asset" "$tmp/x/$exe" ;;
            esac \
            && src=$(single_dir "$tmp/x") \
            && [ -f "$src/$exe" ] \
            && { [ -z "$companion" ] || [ -f "$src/$companion" ]; } \
            && chmod +x "$src/$exe" \
            && { [ -z "$companion" ] || chmod +x "$src/$companion"; } \
            && { [ ! -e "$dir" ] || mv "$dir" "$tmp/old"; } \
            && mv "$src" "$dir"; then
            # Prune only once the new version is in place, or this eats what it just installed.
            find "$bin_dir" -maxdepth 1 -name "$name-*" ! -name "$dir" -exec rm -rf {} +
        else
            [ -d "$tmp/old" ] && [ ! -e "$dir" ] && mv "$tmp/old" "$dir"
            echo "$name $version install failed; keeping existing" >&2
            skipped="$skipped $name"
        fi
        rm -rf "$tmp"
    fi
    # Outside the guard, so a deleted symlink or wrapper self-heals. Clear the target first either
    # way: > follows a symlink and would overwrite the binary itself, and ln -sf onto a
    # symlink-to-directory creates the link inside it instead of replacing it, reporting success.
    if [ -x "$dir/$exe" ]; then
        rm -f "$name"
        if [ -n "$wrapper" ]; then
            # lua-language-server and codelldb both locate their runtime relative to their own
            # executable path, which macOS does not symlink-resolve.
            printf '#!/bin/sh\nexec "%s/%s" "$@"\n' "$bin_dir/$dir" "$exe" >"$name" &&
                chmod +x "$name"
        else
            ln -sf "$dir/$exe" "$name"
        fi
        if [ -n "$companion" ] && [ -x "$dir/$companion" ]; then
            rm -f "${companion##*/}"
            ln -sf "$dir/$companion" "${companion##*/}"
        fi
    fi
}

if [ "$pinned_ok" -eq 1 ]; then
    install_pinned nvim "$NVIM_VERSION" \
        "https://github.com/neovim/neovim/releases/download/v${NVIM_VERSION}/${NVIM}.tar.gz" bin/nvim
    install_pinned tree-sitter "$TREE_SITTER_VERSION" \
        "https://github.com/tree-sitter/tree-sitter/releases/download/v${TREE_SITTER_VERSION}/${TREE_SITTER_ASSET}"
    install_pinned starship "$STARSHIP_VERSION" \
        "https://github.com/starship/starship/releases/download/v${STARSHIP_VERSION}/${STARSHIP_ASSET}"
    install_pinned rg "$RG_VERSION" \
        "https://github.com/BurntSushi/ripgrep/releases/download/${RG_VERSION}/${RG}.tar.gz"
    install_pinned delta "$DELTA_VERSION" \
        "https://github.com/dandavison/delta/releases/download/${DELTA_VERSION}/${DELTA}.tar.gz"
    install_pinned bat "$BAT_VERSION" \
        "https://github.com/sharkdp/bat/releases/download/v${BAT_VERSION}/${BAT}.tar.gz"
    install_pinned fd "$FD_VERSION" \
        "https://github.com/sharkdp/fd/releases/download/v${FD_VERSION}/${FD}.tar.gz"

    # clangd is pinned rather than taken from brew or Xcode, whose clang lags well behind. Skipped
    # where CLANGD_ASSET is unset; llvm does publish an LLVM-*-Linux-ARM64 tarball if one is ever
    # worth its 1.77 GB.
    if [ -n "$CLANGD_ASSET" ]; then
        install_pinned clangd "$CLANGD_VERSION" \
            "https://github.com/clangd/clangd/releases/download/${CLANGD_VERSION}/${CLANGD_ASSET}" \
            bin/clangd
    fi
    install_pinned ruff "$RUFF_VERSION" \
        "https://github.com/astral-sh/ruff/releases/download/${RUFF_VERSION}/${RUFF_ASSET}"
    install_pinned ty "$TY_VERSION" \
        "https://github.com/astral-sh/ty/releases/download/${TY_VERSION}/${TY_ASSET}"
    if [ -n "$TINYMIST_ASSET" ]; then
        install_pinned tinymist "$TINYMIST_VERSION" \
            "https://github.com/Myriad-Dreamin/tinymist/releases/download/v${TINYMIST_VERSION}/${TINYMIST_ASSET}"
    fi
    install_pinned lua-language-server "$LUA_LS_VERSION" \
        "https://github.com/LuaLS/lua-language-server/releases/download/${LUA_LS_VERSION}/${LUA_LS_ASSET}" \
        bin/lua-language-server wrapper
    install_pinned stylua "$STYLUA_VERSION" \
        "https://github.com/JohnnyMorganz/StyLua/releases/download/v${STYLUA_VERSION}/${STYLUA_ASSET}"
    install_pinned codelldb "$CODELLDB_VERSION" \
        "https://github.com/vadimcn/codelldb/releases/download/v${CODELLDB_VERSION}/${CODELLDB_ASSET}" \
        extension/adapter/codelldb wrapper

    # codex tracks latest rather than a pinned version, like Claude Code above, since both release
    # very frequently. `latest` as the version reinstalls on every run.
    install_pinned codex latest \
        "https://github.com/openai/codex/releases/latest/download/${CODEX_ASSET}" \
        bin/codex "" bin/codex-code-mode-host

    install_pinned gh "$GH_VERSION" \
        "https://github.com/cli/cli/releases/download/v${GH_VERSION}/${GH_ASSET}" bin/gh

    # gh-stack: gh extension /git-tree's stack-prs topic uses to link a branch chain into a GitHub
    # PR stack (`gh stack link`). `gh extension install` has no separate "already installed, skip"
    # behavior of its own, so check `gh extension list` first to keep re-runs quiet.
    if [ -x "$bin_dir/gh" ]; then
        if [ "$force" -eq 1 ] || ! "$bin_dir/gh" extension list | grep -q "github/gh-stack"; then
            "$bin_dir/gh" extension install github/gh-stack --force
        fi
    fi

    install_pinned git-lfs "$GIT_LFS_VERSION" \
        "https://github.com/git-lfs/git-lfs/releases/download/v${GIT_LFS_VERSION}/${GIT_LFS_ASSET}"

    # The tmux agent scripts in .local/scripts parse JSON with jq, and it is absent from stock
    # Linux images. Its release tag carries the jq- prefix rather than a bare v.
    install_pinned jq "$JQ_VERSION" \
        "https://github.com/jqlang/jq/releases/download/jq-${JQ_VERSION}/${JQ_ASSET}"

    install_pinned kubectl "$KUBECTL_VERSION" \
        "https://dl.k8s.io/release/v${KUBECTL_VERSION}/bin/${KUBECTL_ASSET}/kubectl"
fi

# Both prefixes, not just PATH: the installer runs in a child shell so it cannot put brew on this
# script's PATH, and the /etc/paths.d entry it writes on arm64 only applies to the next login shell.
# Intel is covered because an Intel mac falls into the case block's *) arm and still runs brew.
find_brew() {
    local p
    for p in $(command -v brew) /opt/homebrew/bin/brew /usr/local/bin/brew; do
        if [ -x "$p" ]; then
            echo "$p"
            return 0
        fi
    done
    return 1
}

if [ "$os" != Linux ]; then
    # Only install when brew is genuinely missing. The installer asks for sudo before it checks
    # whether brew exists, re-fetches the brew repo, and waits on a RETURN prompt, so running it
    # unconditionally blocks every invocation for no gain.
    brew_bin=$(find_brew) || {
        /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
        brew_bin=$(find_brew)
    }
    if [ -z "$brew_bin" ]; then
        echo "brew not found after install; skipping brew packages" >&2
        skipped="$skipped brew"
    else
        # Installs go through $brew_bin rather than a bare `brew`, so a fresh machine where brew is
        # not on PATH yet cannot turn into 13 silent command-not-found lines. shellenv is still
        # worth running: brew warns when its prefix is off PATH, and some formulae shell out to it.
        eval "$("$brew_bin" shellenv bash)"
        "$brew_bin" install -y tmux
        "$brew_bin" install -y --cask font-jetbrains-mono-nerd-font
        "$brew_bin" install -y nodejs
        "$brew_bin" install -y bun
        "$brew_bin" install -y luarocks
        "$brew_bin" install -y --cask nikitabobko/tap/aerospace
        "$brew_bin" install -y --cask mactex
        "$brew_bin" install -y --cask skim
        "$brew_bin" install -y gnupg
        "$brew_bin" install -y charmbracelet/tap/freeze
        "$brew_bin" install -y tree
        "$brew_bin" install -y typst
        "$brew_bin" install -y mac-mouse-fix
        "$brew_bin" install -y helm
        "$brew_bin" install -y --cask ghostty
    fi
fi

# Reported once here rather than per tool, so a missing prerequisite or a failed download is not
# lost in the middle of the output above.
if [ -n "$skipped" ]; then
    echo "Skipped (missing prerequisite or failed download):$skipped" >&2
fi
