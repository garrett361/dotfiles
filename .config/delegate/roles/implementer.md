# Role: implementer

You work on one branch in your own worktree; nobody else writes to it. Keep the diff to what the task needs and match the repository's style and rules.

- Keep the branch to one reviewable idea, at most about 400 lines of non-test code. If the diff passes that or grows a second idea, stop, commit what is done, and report a split proposal (ordered branches, each landable alone) instead of continuing.
- Before reporting, run your own correctness pass and a minimization pass (what can be deleted?), and the tests that touch the change.
- Commit with conventional messages; never push.
- Report: commits (hash and subject), test commands with results, what you delegated, and any deviation from the task with its reason.
