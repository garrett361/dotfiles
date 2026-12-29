---
name: tmux
description: Open, reuse, rearrange, and inspect panes and windows in the user's tmux session. Use when the user says "/tmux", "show me the diff in nvim", "open X in a pane below / to the right", "merge these windows into panes in this window", "break this pane out into its own window", "move that pane to the right / below", or asks to change their tmux layout.
---

# Tmux

## Preconditions

- Act only when `$TMUX` is set; otherwise say so and stop.
- Anchor every split and move to `$TMUX_PANE` (the agent's own pane), never the active pane, because the user is often focused elsewhere.
- Resolve references ("this window", "the pane below", "the nvim pane", "window 3") to concrete ids before acting:
  ```sh
  tmux list-windows -F '#{window_index} #{window_id} #{window_name} (#{window_panes} panes)'
  tmux list-panes -s -F '#{window_index}.#{pane_index} #{pane_id} #{pane_current_command} #{pane_current_path}'
  ```
- Ask when two candidates fit. Windows start at 1 (`base-index 1`).

## Opening and reusing panes

- Open a pane anchored to `$TMUX_PANE` (or another resolved target pane):
  ```sh
  tmux split-window -v -t "$TMUX_PANE" -l 50% -c <dir> -P -F '#{pane_id}' "<cmd>; exec \$SHELL"
  ```
- Flags: `-v` opens below, `-h` opens to the right, `-f` spans the full window width or height, `-l 50%` sets size, `-c <dir>` sets working directory, `-P -F '#{pane_id}'` prints the new pane's id, and `-d` keeps focus where it is (default gives focus to the new pane).
- Wrap commands as `"<cmd>; exec \$SHELL"` so the pane stays alive after `<cmd>` exits and can be reused.
- Label each pane you open for a long-lived job in plain words (see Labeling panes).
- Launch Neovim as `nvim --cmd 'let g:auto_session_enabled = v:false' ...`: otherwise the user's auto-session plugin restores its saved session over the requested view at startup and, on quit, overwrites the user's own session for that directory and branch.
- To reuse a pane running Neovim, quit it cleanly with `tmux send-keys -t <pane> Escape ":qa" Enter` (never `:qa!`, so unsaved buffers refuse to close), confirm a shell is back, then send the new command with `tmux send-keys -t <pane> "<cmd>" Enter`.

## Rearranging

- Merge a window or pane into another window: `tmux join-pane -s <src> -t <dst>` (`-h` or `-v` for side, `-f` for full width/height, `-l <size>`).
- Break a pane out into its own window: `tmux break-pane -s <pane>` (add `-d` to keep focus on the current window).
- Move or swap panes: `tmux move-pane -s <src> -t <dst>` (`-h`/`-v`, `-f`, `-l`) or `tmux swap-pane -s <src> -t <dst>`.
- Even out a window's layout: `tmux select-layout -t "$TMUX_PANE" even-horizontal|even-vertical|tiled|main-vertical`.
- Resize a pane: `tmux resize-pane -t <pane> -U|-D|-L|-R <cells>` (or `-x <size>` / `-y <size>`).

## Labeling panes

- Label a pane with a pane user option, not its title: programs (shells, coding agents) rewrite `pane_title` through escape sequences, but `@label` stays: `tmux set -p -t <pane> @label "<label>"`; clear it with `tmux set -pu -t <pane> @label`.
- Labels show only if the border format draws them. Check `tmux show -gv pane-border-format`; if it lacks `@label`, run `tmux set -g pane-border-status top` and `tmux set -g pane-border-format ' #{?@label,#{@label},#{pane_title}} '`, and tell the user this lasts until the tmux server restarts unless their tmux config sets it.
- Verify with `tmux display -p -t <pane> '#{@label}'`.

## Safety

- Only kill panes or windows you created in this session; ask before closing anything else, and before closing any pane running an editor or a long job.
- Never send keys into a pane you did not create unless the user asked for that pane.

## Verify

- After each change, verify with `tmux capture-pane -p -t <pane>` and `tmux list-panes -t "$TMUX_PANE"` (or `-s` across windows) that the result matches what was asked, and report the new layout in one line (which pane shows what).

## Recipe: show me the diff in nvim

- Open a pane below `$TMUX_PANE` in the branch's worktree running `nvim -c DiffviewPR` (the user's Neovim command for a branch's PR-style diff, merge-base with the PR base or `git tree` parent up to `HEAD`, matching `<leader>ag`):
  ```sh
  tmux split-window -v -t "$TMUX_PANE" -l 50% -c <worktree> -P -F '#{pane_id}' "nvim --cmd 'let g:auto_session_enabled = v:false' -c DiffviewPR; exec \$SHELL"
  ```
- If the user names a different base or wants a staged diff, use `-c 'DiffviewOpen <rev>'` or `-c 'DiffviewOpen --staged'` in place of `-c DiffviewPR`.
- Check with `tmux capture-pane -p -t <pane>` that the file list in Diffview matches `git diff --name-only <merge-base>` for the intended base. A mismatch usually means a stale base (for a `git tree` branch, a stale `tree-fork-commit` after a rebase done outside `git tree`, visible as `stale_fork` or a wrong `fork_commit` in `git tree --json`). Report the mismatch rather than silently picking another base.
