# Plan a handoff

Two phases: plan as if for a stranger, then hand off to a fresh worktree instead of implementing. Planning for a fresh reader from the start avoids a late, lossy rewrite from conversation-shaped notes to a self-contained document.

## 1. Plan, written for a stranger

Use plan mode if your harness has one; otherwise explore and design without editing repository files. Hold every draft to one bar throughout, not only at the end: could a fresh agent with **zero access to this conversation** pick this plan up and execute it correctly?

- No "as discussed above" or "per your last message": restate the reasoning inline.
- Give file paths and function names in full each time they matter, not just the first time.
- Resolve open questions with the user instead of leaving implicit assumptions a fresh reader could not recover.

## 2. On approval, hand off and stop

Once the plan is approved:

1. Create the worktree and branch: follow the `/git-tree` skill's `new-branch` topic (`new-branch.md`).
2. Write the approved plan into `PLAN.md` in the new worktree (copy phase 1's output rather than summarizing it). If `PLAN.md` already exists there, ask the user what filename to use instead of overwriting it. Use the agreed filename throughout, including remote commits and cleanup instructions. If the implementing agent will run on another machine, commit the plan file so it can be pulled, and state in the plan that the implementer removes it in a final commit before review. Otherwise leave it untracked.
3. Report the worktree path and branch name. Report the exact plan path and, if it differs from `PLAN.md`, tell the user to name it explicitly during pickup. **Stop.**

## Rules

- **Never implement the plan after the handoff.** The fresh agent implements it in its own session with clean context. Even if the user's approval sounds like authorization to continue ("let's start", "get to implementing", "let's go"), read that as kicking off the handoff; if genuinely ambiguous, ask before writing any code.
- **Do not assume the parent worktree is clean.** Investigate and flag unfamiliar state (a submodule mid-rebase, an unrelated dirty index, or other unexpected changes) to the user rather than silently working around it, unless the user explicitly authorizes a specific resolution.
