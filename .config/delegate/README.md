# Delegation preferences

Read this before your first delegation. Target names refer to `config.toml`.

When editing this file or any of these personal delegation notes, describe intent and practice, and avoid naming dg flags, commands or config keys where you can: dg's help (`dg --help`) is the source of truth for how, and it stays current as the API changes.

## Which target for what

- `astra`: implementation (runs the tests, commits in a worktree you give it) and correctness reviews. A strong all-round worker.
- `neon`: design and structural-safety reviews, and drafting prose. Paid per token, so prefer it for work that needs it. It runs shell commands unattended only when the task has full access; for read-only work, tell it to use file tools.
- `glm`: free; suits implementing a narrowly scoped plan, and re-checks. Its reviews often add a real finding, but its approval alone is a weak signal. A review takes about 20 minutes.
- `flash`: free; suits implementing a narrowly scoped plan, and verifying work against a numbered list with file and line evidence. As a reviewer it finds real defects but tends to propose fixes that add code where deleting would do. When asked to shorten text it can cut too much: name what must stay.
- When the user names none of these, choose from these notes; when the user's words are ambiguous, ask.

## Personas

dg has no built-in roles: a persona is a way of briefing and launching a worker, and its brief says what is wanted.

- Overseer: a worker allowed to delegate once. Brief the outcome, the hard rules and the report shape; leave decomposition, model choice, parallelism and review method to it. It can save its own context by handing self-contained pieces to a free target (bulky reading, mechanical edits, an extra review pass) while keeping design calls itself. Corrections reach its workers only through it. An overseer with a report schema should wait until its own children settle before ending its turn, since dg treats any turn end as the final report.
- Implementer: works on one branch in its own worktree (`git tree branch` where available), runs its own correctness and minimization review passes before reporting, and reports in a fixed shape (commits, gate result, what it delegated, deviations).
- Integrator: the single writer on an integration branch; merges only commits it is told to, runs the full gate, and gets its merge resolutions reviewed. Send it one merge at a time as queued follow-ups.
- Reviewer: reads a pinned snapshot (`git archive <commit>`), never a live worktree, and gets the requirement and the user's decisions quoted verbatim. For the largest changes, commission a reviewer yourself rather than relying on one the implementer chose.
- Reducer: starts once its inputs settle and merges their results into one list.

## Patterns that worked

- Reviews: prefer capable reviewers from a model family other than the implementer's; add a free model for extra recall if wanted, without treating its approval as clearance. Read a merged fix list, not every raw review.
- Code changes: prefer a capable model to plan and review and a free one to implement a narrow plan, and review the result yourself as well.
- Follow-ups and fixes: send them to the same worker's thread, so it keeps its context.
- Give workers a snapshot or worktree of their own, never a worktree another agent is editing; one writer per branch at any time.
- Put every instruction in the brief; do not queue extra notes onto a running task.
- Briefs are self-contained: restate the repository rules, resource limits, done criteria and attribution that apply; the worker inherits none of your context.
- Answer a worker's question yourself only when the user's instructions settle it; otherwise ask the user. When the right model or effort is unclear, ask, and say when you substituted a value.
- Verify results against the code before relying on them, and report outcomes briefly with task ids.
- Check a worker's numbers yourself: reports have claimed results the code did not show.
- Keep facts that change (allocation ids, commit tips) in one file the briefs point to, not inline in each brief.
- Briefs to `glm` or `flash` (prime-agent): add "Your final message is your reply; do not message other sessions." prime-agent workers otherwise sometimes try to message the sender or a sibling worker through prime-agent's own tool.
- Claude workers (such as haiku) sometimes refuse a follow-up or steer as an instruction that did not come from the user. Put everything in the first brief; if a follow-up is refused, start a new task with the full brief instead of rephrasing the steer.
- Have a large or fast implementation batch reviewed independently before building on it, and ask for tests built from recorded output of the real program whenever the code matches on another tool's messages: tests built on invented messages have passed while the fix never ran.
- If the user will be away, use targets with full access; a worker waiting for an approval only the user can give just stalls.
- Keep exactly one background wait for results running at a time: its exit wakes you on the next event, and a second one only duplicates results.
- To watch a `worker` live, open a tmux pane with `tmux split-window -h "dg watch WORKER_ID; read"`.
- Read-only work (reviews, audits): dg enforces no read-only level, so give the worker full access and say in the brief that it must not edit anything; a level that asks for approval stalls it at its first shell command.
