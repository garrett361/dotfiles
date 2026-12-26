---
name: dotfiles
description: Sync this machine with the dotfiles repo and its sibling repos git_tree and delegate, by pulling remote changes and reinstalling, pushing local commits, or both; or set up or repair a machine (install scripts, GitHub login, unattended git over HTTPS, repo clones). Use when the user says "/dotfiles", "update dotfiles", "sync dotfiles", asks to pull or push dotfiles changes, or to set up a machine or fix git access on one.
---

# Dotfiles

Three repos sit side by side in `~/github/garrett361/`: the public `dotfiles` and `git_tree`, and `delegate`, private in the PrimeIntellect-ai org. `dotfiles/install.sh` installs the last two as editable uv tools (`git tree`, `dg`), and `dotfiles/.config/delegate` must match dg's config format. Do only what the user asked for, a pull, a push, or both (pull first). "Update" means pull. If the request says neither, ask.

To set up a machine, or to repair one where an agent cannot fetch, clone or push unattended, follow `setup.md`.

## Pull

1. If a sibling is not cloned yet, run `dotfiles/get_deps.sh` first. It clones a missing sibling but never updates one.
2. In each repo, `git fetch`, `git status -sb` and `git log --oneline HEAD..@{u}`, and show the user each repo's incoming commits. Only update a repo that has `main` checked out. Pull `dotfiles` and `delegate` together or neither, since a dg config change lands in both. Then ask which repos to pull, naming each one's incoming commits; pull only those approved.
3. dg makes no compatibility promises: a breaking `delegate` commit names a one-time cleanup in its message (`git log HEAD..@{u}` with bodies). Before pulling, check `dg ls --all` for tasks that are `starting`, `running` or `waiting`, and run any cleanup the incoming commits name. Ask first if a cleanup closes workers or deletes dg state.
4. `git pull --autostash` in each repo. `pull.rebase` is on and Claude Code rewrites `claude_global/settings.json` by itself, so a plain pull usually refuses. On a rebase or stash-pop conflict, stop and show it.
5. If the pull changed `dotfiles/get_deps.sh`, show its diff and ask before rerunning it: it is slow and reinstalls every agent harness, including the one running you. Then always run `dotfiles/install.sh`, which picks up new dependencies and skills that editable installs miss.
6. Check `dg doctor` and `git tree -h`.
7. Report what came in per repo, which skills `install.sh` newly linked or retired, any new dependencies, and anything an install step refused or skipped.

## Push

1. Per repo, list unpushed commits (`git log --oneline @{u}..`) and uncommitted changes. Never commit uncommitted work unasked; `settings.json` churn is usually Claude Code's.
2. Push a breaking `delegate` change together with its `dotfiles` config commit, `delegate` first.
3. Only dotfiles has private-strings hooks. Before pushing `git_tree`, read `git diff @{u}..` for keys, emails, hostnames and machine paths; for `delegate`, check only for keys.
4. Ask before each push, naming the repo and its commits. Approval for one repo does not cover another.
