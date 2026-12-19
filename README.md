# dotfiles

Setup:

```
# Install dependencies
./get_deps.sh 

# Set up symlinks and other installation steps
./install.sh

# Clone repo helpers (require gh auth and an ssh key for github.com)
gh auth login
./clone_pi_repos.sh
./clone_forked_repos.sh
```

## Notes

Set `export NVIM_APPNAME=nvim_min` to use the minimal nvim config.

`git-tree`, my stacked-branch / cascading-rebase CLI, lives in its own repo:
<https://github.com/garrett361/git_tree>. `get_deps.sh` clones it as a sibling of this repo and
`install.sh` installs it as an editable `uv` tool (auto-discovered by git as `git tree`).

`.config/delegate` holds the config for `dg` (from the sibling [delegate](https://github.com/PrimeIntellect-ai/delegate) repo, private to the PrimeIntellect-ai org, cloned by `get_deps.sh`) and a README that orchestrating agents read before delegating. Private values stay in the environment: set `DG_PI_URL`, `DG_PI_TEAM_HEADER`, `DG_GLM_MODEL`, `DG_FLASH_MODEL`, `PRIME_API_KEY` and `PRIME_TEAM_ID` before running `dg`; a missing variable makes the targets that use it unavailable. `dg doctor` and `dg capabilities` show what is usable.

`.config/nvim/local_plugins/agent-comments` is a vendored, modified fork of the Lua half of
herdr-nvim, <https://github.com/ChmaraX/herdr-nvim>, MIT, (c) 2026 Adam Chmara. See that
directory's `LICENSE` and `README.md`.

## SSH key via 1Password

1Password holds the ssh key and answers authentication requests over a socket. The private half
never leaves the vault, so no machine needs a key file on disk.

On the mac, once: turn on "Use the SSH agent" in 1Password, add the public key to GitHub as an
authentication key, and create `~/.ssh/config` (machine-local, not installed by `install.sh`) with

```
Host *
  IdentityAgent "~/Library/Group Containers/2BUA8C4S2C.com.1password/t/agent.sock"
```

`ssh -T git@github.com` should then greet you by username.

To use a new remote machine:

1. Add the public key to `~/.ssh/authorized_keys` on the host, or hand it to the provider at
   provision time. To get the key text, copy it from the 1Password item or run `ssh-add -L` on the
   mac, which prints every key the agent holds.
2. Give the host an entry in `~/.ssh/config` on the mac, above the `Host *` block, since ssh keeps
   the first value it finds for each keyword:

   ```
   Host cluster1
     HostName <address>
     User <user>
     ForwardAgent yes
   ```

   Forward only to hosts you trust, never under `Host *`. Forwarding puts a socket on the remote
   host that anything running as you, or as root, can use to authenticate as you until you
   disconnect. It cannot read the key itself.
3. Clone this repo there over ssh, `git clone git@github.com:garrett361/dotfiles.git`, and run
   `./install.sh`, which installs the shell profiles and `~/.ssh/rc` that the rest of this depends
   on. An https remote would bypass the agent entirely and prompt for a password GitHub rejects.

How it works:

1. On the mac `ssh` uses whatever `IdentityAgent` names, which per ssh_config(5) overrides
   `SSH_AUTH_SOCK`. `.zprofile` and `.profile` export that variable too, since it is all that
   ssh-add and anything else skipping `~/.ssh/config` has to go on, and it is what remote hosts use.
2. One key serves every machine, registered once with GitHub. Remote hosts borrow it over the
   forwarded agent rather than holding a key of their own.
3. sshd gives each session a fresh socket path, which a long-lived tmux session outlives, so
   `~/.ssh/rc` keeps `~/.ssh/agent.sock` on a live socket and the profiles export that name instead.
   Without it, `git push` from a pane older than the current session fails.

## Private string hooks

`install.sh` enables `.githooks` for this repository. Commit messages, staged added lines and outgoing commit messages and added lines are checked for the current home path, private-key headers and Python regular expressions from `$GIT_PRIVATE_PATTERNS` (default `~/.config/git-private/patterns`). Keep that file outside every Git work tree, in a private directory (mode 700) with file mode 600. A missing file leaves the generic checks active. Diagnostics give locations and pattern numbers without printing matching content. New branches check commits absent from all remote-tracking branches.

Each POSIX shell dispatcher runs executable files in `.githooks/<hook>.d/` in name order, then `~/.config/git-private/hooks.d/<hook>/`, preserving arguments and replaying stdin to every check. The first failure stops the hook. Add private checks there without changing tracked files. Run `python3 -I tests/test_wiring.py` to test hooks and installation in temporary repositories and homes.
