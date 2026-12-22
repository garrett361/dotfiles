# Reviewing a prime-rl PR

Two phases: first an independent review, then the user's own comments and questions on the PR, which may
arrive while the review is still running or after it. Keep the review independent: finish and report it
before weighing in on the user's points, and do not fold their views into it.

## Gather

- **Read the code under review, at the right commit:** identify the PR (number or URL; else `gh pr view
  --json number,url` on the current branch, confirming with the user if it is empty or unexpected), fetch
  (`git fetch origin pull/N/head main`), and record the head SHA. The base is
  `git merge-base <head> origin/main` after that fetch, since local `main` is often stale. Read from a
  checkout whose `HEAD` equals the head SHA, from `git show <sha>:<path>`, or from a `git archive` snapshot
  in the scratchpad; check `git status` before checking out in the user's worktree. When the user asks to
  check out the PR branch in the current worktree, check out the branch itself with `gh pr checkout N`
  (it fetches the branch tip; a stale `origin/<branch>` can sit behind it), never a detached SHA, then
  confirm `HEAD` equals the head SHA. Submodules may belong
  to another branch, so read pinned dependencies at the PR's pins (see Submodules under Running code).
  If the user says uncommitted local changes are part of the review, the working tree is the source. Say
  which source the review used.
- **Panes for the user's own read:** when the review has its own worktree and the session runs inside tmux (`$TMUX` is set), offer this layout once the review file exists, and again for each next PR of a stack: the agent's pane on the top left, Neovim on the review file on the top right, and Neovim in the PR's worktree across the full width of the bottom half.
  ```
  tmux split-window -h -t "$TMUX_PANE" "nvim <review file>; exec \$SHELL"
  tmux split-window -v -f -l 50% -t "$TMUX_PANE" -c <worktree> "nvim -c 'DiffviewOpen <merge-base>'; exec \$SHELL"
  ```
  `<merge-base>` is `git merge-base <head> <PR base branch>`, the range `gh pr diff` shows; for a stacked PR the base branch is its parent PR's branch, not `main`. Drop the `-c` when Neovim has no diffview.nvim. To move to the next PR, find the pane ids with `tmux list-panes -t "$TMUX_PANE" -F '#{pane_id}'`, open its review file in the top-right Neovim (`tmux send-keys -t <pane> Escape ":e <review file>" Enter`), and send `:qa` to the bottom Neovim, which refuses to quit while a buffer has unsaved changes, then `cd <worktree> && nvim -c 'DiffviewOpen <merge-base>'` to the shell left behind. Give the full paths of the review file and the worktree either way, each on its own line.
- **PR description before the diff:** `gh pr view N --json number,title,body,url,author,headRefOid`. It often
  holds the only evidence (measurements, logs, the failing run), and its claims are review targets too.
- **Scope:** `git diff <base> <head>`, or `gh pr diff N` when it matches. Ignore submodule pointer noise
  (`deps/*`) unless the PR is about them.
- **Pinned versions:** read dependency versions from `uv.lock` at the PR head, not the local `.venv`, which
  belongs to whatever worktree the review was invoked from. When the PR leans on library behavior, ask for or
  locate a local checkout of that exact tag (e.g. torch at `v2.13.0`) and check it is clean at the tag.

## Running code

- **The first pass is read-only.** Review from the diff, the PR body, pinned library sources, and upstream issues, without running the PR's tests or project code. After delivering the review, ask whether to run anything that would settle open findings.
- **The review machine is often the user's laptop** (macOS, no GPUs, and the repo's compute stack is
  linux-only), so even "not gpu" suites and venv builds usually cannot produce meaningful results there. Do
  not build venvs or sync dependencies to try; report such claims as "reported, not checked" instead.
- **Submodules follow the PR's pins:** after checking out the PR, run `git submodule update --init` so
  dependency source matches the pins. Ask first only when that would discard work: a submodule with
  uncommitted changes, or commits that are on no remote branch.
- **Trivial scratch scripts are exempt**: a short pure-Python script with preinstalled packages (shape
  math, regexes over sources, small parsers) is fine without asking.
- **On a cluster, an allocation can run the real thing** (GPU steps, the suite, e2e), but only when the
  user asks; never request one on your own.

## Review

- Fan out reviewers in parallel, read-only, each with the diff and PR body inlined. Lenses, merged for a
  small diff:
  - **Correctness:** what the change does on every path it touches (offload and non-offload, SFT and RL, fresh start and resume), and every consumer of a name or path the change rewrites, across trainer, orchestrator and inference. Before proposing a redesign, check whether the failure can be fixed at the line that fails; prefer that over changes to what runs earlier.
  - **Claims:** every factual statement in new comments and the PR description, verified against the pinned
    library source with `file:line`. Verdict per claim: true, false, or partial.
  - **Evidence:** does the reported data establish causality, and which measurement would settle what it
    does not (e.g. peak allocated next to peak reserved).
  - **Conventions:** the repo's AGENTS.md. The user's own conventions (their CLAUDE.md, and this skill's rules such as committing benchmark code under `benchmarks/scripts/`) govern the user's work only, so leave them out of the review file. When the PR clearly breaks good practice by those rules, tell the user in chat instead.
- When a claim is about library failure modes, have a subagent search upstream issues and note the fix
  version relative to the pinned one.
- Separate measured, code-verified, and inferred in the chat report, not the review file.

## Report

- Lead with a one-line verdict (approve, approve with comments, or request changes) and which items must be addressed before merging. Then critical and borderline findings, each with a recommendation.
- Ask the user before requesting a measurement in the review; it may already exist elsewhere.
- Leave out nits: inaccurate or overstated wording in the PR description, commit messages, or comments that changes no behavior and would not mislead someone acting on the code. The claims lens still checks every claim, but report a false claim only when it matters, for example when it implies a fix or behavior change that did not happen.
- Supporting links are permalinks: prime-rl at the PR head SHA, other repos at the commit SHA of the pinned
  version. Say which links were not opened on GitHub.
- Write the review to `~/tmp/review-prime-rl-<pr#>.md` by default (create `~/tmp/` if missing) and iterate on
  that file with the user; it is pasted into GitHub as the review body. Never post to GitHub without explicit
  approval.
- Start the file with this skeleton. Leave the preamble for the user, who writes their own summary there;
  everything Claude writes goes below the rule:

  ```
  <user's preamble>

  Inline comments are mostly agent-written. Generated below, for your agent:

  ---

  <review body>
  ```

- Open the review body, below the rule, with one or two sentences on what the PR changes and why, in plain words, so the author can correct a misreading before acting on the findings.
- Answer the user's comments and questions in conversation, and fold agreed wording into the file.
- Write the review body for whoever acts on it, often another agent rather than the PR author: just enough to
  be actionable, no more, in plain, terse technical language.
  - Title each top-level item with the issue in a few plain words (e.g. "With more than one table, communication is serialized"), and open each inline comment with it in one sentence. In a comment longer than a couple of sentences (an explanation, a diagram, or code), put a short bold label first, e.g. "**Pickle safety:**"; a one-line comment needs none. Then the mechanism in one or two sentences, the permalink, and the fix. No side notes, estimates, or caveats about how a finding was verified. Phrase it as a friendly, direct colleague would: state the issue and its impact plainly, then propose the fix ("Suggest..."), never a verdict such as "this is wrong" and never as a question: check each proposed fix first (trace it, and run a minimal CPU reproduction when one is feasible) and say in chat, not in the comment, what stayed unverified. Be honest about severity: don't call a real problem "small" or a must-fix "a thought". Short sentences.
  - Define every symbol and unit on first use, and give each quantity exactly one name, including in diagrams.
  - Describe only the code at head. Do not cite commit messages, earlier revisions, or where a claim was first
    written; link the current line that makes or contradicts it.
  - Every claim about another repo's code (vLLM, torch, ModelExpress, ...) carries a markdown hyperlink to the exact lines at the commit SHA of the pinned version: resolve the tag to its commit and check the file there matches the installed one. This applies to inline comments too.
  - Corrections and bugs: a GitHub permalink at the PR head SHA with line numbers
    (`.../blob/<sha>/<path>#L<a>-L<b>`) for every location, the defect in one or two sentences, and the
    expected behavior. Show every suggested code change as code, never only in prose: a minimal diff or
    copy-pasteable snippet, even for a one-line fix, or a few lines of pseudocode for a larger change. Permalinks render in the GitHub
    UI and are precise enough for an agent to act on.
    GitHub expands a raw prime-rl permalink into a code snippet, so put it at the end of a sentence, never
    inside parentheses or markdown link syntax.
  - Design changes: the design goal, the main shortcomings of the current code (with permalinks), and
    pseudocode of the proposed shape. Do not write a full implementation.

## Walkthrough and pending inline comments

After writing the review file, report it in one short message and wait: ask no questions and start no walkthrough until
the user has sent their own comments on the PR. Then go through the findings with the user one item at a time, with a
recommendation. For each, the user decides: edit it, keep it in the top-level review, move or
copy it into an inline code comment, or drop it.

- **Short top-level items:** often one sentence, with a hyperlink to the exact upstream line that proves the claim,
  so an agent can verify it in one click. The inline comment carries the detail.
- **Links into other repos:** markdown hyperlinks at a commit SHA, not a branch or tag. prime-rl links stay raw
  permalinks at the PR head SHA so GitHub renders them. Before citing a line in a repo not cloned locally, fetch it
  at that SHA (`gh api 'repos/<o>/<r>/contents/<path>?ref=<sha>' -q .content | base64 -d`) and check the numbers.
- **Inline comments go into one pending review:**
  - GitHub allows one pending review per user per PR; check for one first (`gh api repos/<o>/<r>/pulls/N/reviews`,
    state `PENDING`).
  - Create it with `gh api -X POST repos/<o>/<r>/pulls/N/reviews --input <json>`: `commit_id` = head SHA, a
    `comments` array (`path`, `line`, `side: RIGHT`, plus `start_line`/`start_side` for ranges), and no `event`,
    so it stays pending.
  - Add later comments with the GraphQL `addPullRequestReviewThread` mutation (`pullRequestReviewId` = the review's
    `node_id`). The REST `pulls/N/comments` endpoint publishes immediately, so never use it here.
  - Always create the inline comments as a pending review first, even when the user asks to post the whole review, so they can be checked in the GitHub UI before anything is public.
  - Never submit the review unless the user explicitly asks, in this conversation, for it to be submitted; then confirm the verdict (Comment, Approve, Request changes) first and submit the body with `gh api -X POST repos/<o>/<r>/pulls/N/reviews/<id>/events` (`body`, `event`). Otherwise the user submits it from the GitHub UI.
  - Keep each inline comment to one or two sentences, about as long as the matching bullet in the review file.
    Go longer only when pseudocode or a suggested replacement is needed to explain the change.
  - A comment's line must fall inside a diff hunk. When the code at fault is unchanged (outside the diff), anchor
    the comment on the nearest related diff line (e.g. the changed line that calls it) and end a sentence in the
    comment with a raw prime-rl permalink to the out-of-diff lines, so GitHub renders them as a snippet in the thread.
    If no changed line calls it or relates to it, keep the item top-level instead of anchoring it on an unrelated line.
  - Before posting, confirm the PR head is still the SHA the line numbers were read at (`gh pr view N --json
    headRefOid`), and read each anchor line from that SHA to check it holds what the comment is about. If the
    head moved, re-read the lines at the new head and post against it.
  - A range comment displays under its last line, so end the range on the line the comment is about (e.g. the
    second of two paragraphs, not the last bullet of a list that follows them).
  - The user marks items to inline in the review file (e.g. a trailing `GG: inline`). After posting, delete each
    item moved inline from the review file, with no status tag, so the file never duplicates the pending review.
    An item the user keeps in both places stays top-level in short form, with the detail in the inline comment.
    Inline comments name the item's topic rather than its number, since deleting items renumbers the rest.
- **Side questions** raised during the walkthrough ("is this patch needed?", "did someone already do this?") go to
  subagents; fold the answers into the relevant item rather than adding sections.

## Follow-up review: tracking the user's earlier comments

When the user has already reviewed the PR and wants to know what became of that feedback, this is a third
deliverable next to the independent review, not a replacement for it.

- **Gather every comment with its anchor:** `gh api repos/{owner}/{repo}/pulls/N/reviews` (review bodies,
  which often hold the design-level feedback), `.../pulls/N/comments` (inline threads; group by
  `in_reply_to_id`), and `.../issues/N/comments`, all with `--paginate`. Record each comment's
  `original_commit_id` and the review summary's requests (e.g. "verify this e2e"). Include bot findings
  the user replied to or that touch the same code. Split a design-level review body into its separate
  asks (each proposal, question, and suggested test) and track each one.
- **Check whether the author replied at all:** list `user.login` across every thread. When there are no
  replies, every "why?" was answered only by code or the PR description, if at all.
- **Diff from the anchor, not from main:** `gh api repos/{owner}/{repo}/compare/<anchor>...<head>` with
  `-H "Accept: application/vnd.github.diff"`, plus the commit messages since the anchor. Merges from main
  inflate this diff; restrict it to the PR's own files.
- **Keep independence:** the independent reviewers get the head diff and PR body, not the earlier
  comments. A separate agent does the tracking.
- **Verify against head code, not commit messages.** "Address review" commits often revert rather than
  fix. Code at head can be read from a snapshot: `git fetch origin pull/N/head` in a clean checkout, then
  `git archive FETCH_HEAD | tar -x -C <scratch dir>`. To confirm a revert, diff the file between the merge
  base and head: no output means it is back to main.
- **One verdict per comment, from a fixed set:** addressed as suggested; addressed differently; mooted
  (the code was deleted); reverted (the change commented on was dropped instead of justified); partial;
  answered in thread only; not addressed. Judge the code change and the answer separately: a question
  ("why did this change?") answered only by a revert leaves the reason unstated, which matters when the
  revert itself has consequences.
- **Check each fix for what it reopens:** a revert can bring back a bot finding or remove a capability
  the PR description still claims. A request to run something (e2e, a benchmark) is addressed only if the
  PR shows a run on the post-fix head that exercises the affected path. When the PR does not name the
  commit a run used, compare the request's timestamp with the commit dates and say the run is undated.
- **Separate the user's own asks from their consequences:** when a fix the user requested (e.g. "drop this
  workaround") is what reopens a bug, say so, so the follow-up is a decision for the user, not a
  complaint about the author.
- **Report:** a table of comment (permalink), verdict, evidence at head `file:line`, follow-up, then
  drafted replies for the comments worth re-raising. Keep rows short; put long evidence in a list below.

## The user's comments

- Answer each comment or question against the code and sources, with `file:line`. Push back when the user's
  reading does not hold, and revise earlier findings when a comment exposes a mistake.
- Comments often arrive in bursts while the user reads the diff, sent mainly so they are not lost. Answer
  each briefly in chat and leave the review file alone until the user says they are done. Then reconcile
  the comments with the independent review: merge overlaps, and decide with the user, item by item,
  what goes top-level, what goes inline, and what is dropped.
- When the user drafts a GitHub comment, check every claim in it and propose precise wording with
  supporting permalinks, and put it in the review file once agreed.
- Do not edit the PR's code unless asked; the output is review text.
