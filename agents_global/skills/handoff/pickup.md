# Pick up a handed-off plan

This worktree and its plan file (defaulting to `PLAN.md`) were produced by another session in the handoff skill's plan mode, which already resolved open questions with the user and got the plan approved. You have none of that conversation's context, only what is written down. Treat the plan as trustworthy rather than re-litigating it from scratch, but verify it against the repository instead of executing it blind.

## 1. Read the plan, then verify what it points at

Read the plan file the user named in full, defaulting to `PLAN.md` in the current worktree. If that file is missing, ask the user where it is rather than guessing or falling back to planning. Then read the specific files, functions, and line ranges the plan names closely enough to confirm the plan's claims still hold (catching moved functions, renamed fields, or code changed since the plan was written).

If anything conflicts with the plan, or an open question was left unresolved (including any flagged by the plan's author), stop and raise it with the user before writing code. Out-of-scope caveats and future-work notes are not unresolved questions; those are the plan working as intended.

## 2. Summarize before implementing

Post a concise summary of what you are about to do: the goal, the key design decisions the plan made and why, the files you will touch, and whether you will orchestrate or implement directly (step 3) and how you will split the work. This is a checkpoint by inspection, not a formal approval gate: the user can redirect before you build on a misreading. Fold in any extra context or emphasis the user passed at invocation; if it changes scope or conflicts with the plan file, say so explicitly rather than silently picking one.

## 3. Orchestrate or implement

Unless subagents are unavailable or delegating would cost about as much as doing the work, delegate to subagents and spend your own context on the plan-level picture: whether the pieces still add up to the plan. Ask for concise reports, read diffs rather than whole files, and have subagents run verbose commands.

- **Briefs**: a subagent starts with none of your context, so name the plan file and section, files, repository rules, and how to verify. Tell it to stop and report rather than improvising, and to end with what changed, any departure from the brief, and open questions.
- **Review**: read every diff yourself against the plan, the repository's rules and patterns, and general good practice, and send it back until it passes.
- **Deviations**: decide tactical ones yourself; take anything that changes a plan decision, the scope, or user-visible behavior to the user first, as in step 1.
- **Progress log**: keep the progress log in that same plan file as a `## Progress and deviations` section at the end, updated as units land. If it already exists, resume from it.
- **Parallelism**: in a shared worktree, run subagents in parallel only across disjoint files, and only you stage, commit, or touch branches. For more parallel work, give subagents their own worktrees off this branch and merge their work back yourself.

If you implement directly, hold your own work to the same review, deviations, and progress-log rules.

## 4. Verify and summarize

Run the plan's verification section and summarize what was done, every deviation, and anything unresolved.
