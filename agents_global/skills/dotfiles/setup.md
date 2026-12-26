# Set up or repair a machine

Use this on a new machine, and on an existing one where something below is missing, for example an agent that cannot fetch, clone a submodule or push without someone approving an ssh key prompt.

Non-interactive shells (`ssh host 'cmd'`, agent tool calls) skip `.profile` and `.zprofile`, which are the only place `~/.local/bin/<arch>` joins `PATH`. Tools installed there (`gh`, `git-lfs`, ...) are then "not found": call them by full path, or start the command with `export PATH=$HOME/.local/bin/$(uname -m):$HOME/.local/bin:$PATH`.

1. Install: `./get_deps.sh` (slow; clones missing siblings and reinstalls every agent harness), then `./install.sh`. Skip `get_deps.sh` on a machine that already has the tools.
   - Verify git-tree after install: `man -w git-tree` finds the man page (or `~/.local/share/man/man1/git-tree.1` exists) and `git tree skills` reports the skill installed in both `~/.claude/skills` and `~/.agents/skills`.
2. GitHub login, stored in gh's own config (`~/.config/gh/hosts.yml`) so every shell has it: check with `env -u GH_TOKEN gh auth status`. A `GH_TOKEN` exported only by interactive shell profiles is missing from agent and other non-interactive shells. If it is not logged in, the user runs `gh auth login` once (interactive); if a token already exists in the login environment, store it without printing it: `bash -lc 'printf %s "$GH_TOKEN" | env -u GH_TOKEN gh auth login --with-token'`.
3. Unattended git over HTTPS, so fetch, submodules and push work while nobody can approve an ssh key:
   - `touch ~/.gitconfig` first. `git config --global` writes to `~/.gitconfig` when it exists and otherwise to `~/.config/git/config`, which `install.sh` links into this public repo; machine paths written there show up as a dotfiles diff.
   - `gh auth setup-git` sets gh as the credential helper for github.com by its resolved, versioned path; in `~/.gitconfig`, change that path to the stable `~/.local/bin/<arch>/gh` link so a gh upgrade does not break it.
   - `git config --global url."https://github.com/".insteadOf git@github.com:` and `git config --global --add url."https://github.com/".insteadOf ssh://git@github.com/`, so ssh remotes and submodule URLs go over HTTPS.
4. Repos: `./clone_pi_repos.sh` and `./clone_forked_repos.sh`; both refuse to prompt for credentials, so step 3 must work first.
5. Check from another machine, non-interactively and without the token in the environment: `ssh <host> 'env -u GH_TOKEN GIT_TERMINAL_PROMPT=0 git ls-remote https://github.com/<org>/<private repo> HEAD'` prints a commit, and `git -C ~/github/garrett361/dotfiles status -s .config/git/config` on the host prints nothing.
