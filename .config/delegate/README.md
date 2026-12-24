# Delegation preferences

Read this before your first delegation. Target names refer to `config.toml`.

When editing this file or any of these personal delegation notes, describe intent and practice, and avoid naming dg flags, commands or config keys where you can: dg's help (`dg --help`) is the source of truth for how, and it stays current as the API changes.

## Which target for what

- `astra`: implementation (runs the tests, commits in a worktree you give it) and correctness reviews. A strong all-round worker, on the ChatGPT plan; its weekly quota can run out (check capabilities). The user prefers `neon` where either would do, because `neon` costs less per task; choose `astra` when the work needs a second model family beside a `neon` author or reviewer.
- `pi-astra`: the same family through Prime, billed per token at roughly ten times neon's cost per review. Very thorough, with dense evidence; use it for the reviews that matter most, or when astra's quota is out.
- `neon`: design and structural-safety reviews, and drafting prose. Fast (minutes) and cheap per task, with strong, contrarian findings. It runs shell commands unattended only when the task has full access. Its harness had no GitHub login, so give GitHub reading to another target or paste the text in.
- `opus`: not used by default, to keep Anthropic spend to the orchestrator itself. Design reviews and second opinions through Prime, cheap per review. It inherits the orchestrator's permission ceiling: from an approval-required session it stalls, so use the session's own subagents there.
- `glm` and `flash`: free for us (dg still prices them at upstream rates, so its cost totals overstate them). Use them freely for narrow work: numbered claim checks with path:line evidence (very reliable), code maps, implementing a narrow plan, re-checks. On sprawling analysis they are slow and read a lot (one took 28 minutes); split such work or give it a sharper brief. As reviewers they find real defects, but their approval is a weak signal. flash, asked to shorten text, can cut too much: name what must stay.
- `glm54`: an external GLM, paid but cheap: careful reading and extraction (book chapters with page citations held up well; about one point in seven needed correction by a stronger merger), scoped implementation, a second review pass.
- `mini` and `small`: Inkling 2 mini and small (fast), very cheap: extracting facts, summarizing long logs (mini); tracing code paths and checking a diff against a plan (small).
- The untracked local config can add more free targets whose model names should stay private; `dg capabilities` lists every target with its note.
- When the user names none of these, choose from these notes; when the user's words are ambiguous, ask.

## Roles

dg has no built-in roles. A role is a short brief fragment in `roles/` (overseer, plan reviewer, implementer, integrator, reviewer, distributed-robustness reviewer, claim checker, auditor, source reader, report keeper, record keeper): start a worker with the role file followed by the task. Read `roles/README.md`. Add or sharpen a role when using one teaches something.

## Patterns that worked

- Reviews: prefer capable reviewers from a model family other than the implementer's; add a free model for extra recall if wanted, without treating its approval as clearance. Read a merged fix list, not every raw review.
- Give a review at least `high` effort, and the review that gates a merge `high` or above. Two blind-scored comparisons back this. In one, on a single diff, `astra` and `neon` at their top settings caught both high-severity defects, and `astra` at the top was the cleanest. In the other, on two diffs with known bugs and one or two runs per cell, `astra` and `neon` caught about 15% of the known bugs at `low` and about 43% at `high`. The top settings (`max`, `xhigh`) cost 1.6 to 2 times the tokens with no gain in known-bug recall, although `astra` at `max` found more additional real defects. Free reviewers caught at most about a third of the known bugs whatever the effort: `glm` about 27% at both `low` and `max`, `glm54` 5% at `low` and 28% at `max`. Use them for extra recall, never as clearance.
- Code changes: prefer a capable model to plan and review and a free one to implement a narrow plan, and review the result yourself as well.
- After each fix round, have a fresh cheap claim checker mark every review finding fixed or not against the new commit instead of trusting the implementer's report: in one project about half of the fix rounds came back partial or added a new defect. If the same code needs a third round, move it to a stronger implementer.
- Follow-ups and fixes: send them to the same worker's thread, so it keeps its context.
- Give workers a snapshot or worktree of their own, never a worktree another agent is editing; one writer per branch at any time.
- Put every instruction in the brief; do not queue extra notes onto a running task. A decision that changes the task while it runs can go in with `dg steer`; that has worked on agy workers.
- Briefs are self-contained: restate the repository rules, resource limits, done criteria and attribution that apply; the worker inherits none of your context.
- Set `effort` on every target you rely on for hard work. A target without one inherits its harness's default, which can be the lowest level (codex reads `model_reasoning_effort` from its own config, agy sends low), and `dg capabilities` then shows `null`. For claude-harness targets the accepted list is Claude Code's enum, not what the routed model honors.
- Answer a worker's question yourself only when the user's instructions settle it; otherwise ask the user. When the right model or effort is unclear, ask, and say when you substituted a value.
- Verify results against the code before relying on them, and report outcomes briefly with task ids.
- Check a worker's numbers yourself: reports have claimed results the code did not show.
- When a result looks empty or off-topic, read the worker's earlier messages: its last message is its result, and a chatty tail can bury the real report (a glm claim checker replied to its own stale background timers after reporting).
- Keep facts that change (allocation ids, commit tips) in one file the briefs point to, not inline in each brief.
- Briefs to `glm` or `flash` (prime-agent): add "Your final message is your reply; do not message other sessions." prime-agent workers otherwise sometimes try to message the sender or a sibling worker through prime-agent's own tool.
- Claude workers (such as haiku) sometimes refuse a follow-up or steer as an instruction that did not come from the user. Put everything in the first brief; if a follow-up is refused, start a new task with the full brief instead of rephrasing the steer.
- Have a large or fast implementation batch reviewed independently before building on it, and ask for tests built from recorded output of the real program whenever the code matches on another tool's messages: tests built on invented messages have passed while the fix never ran.
- If the user will be away, use targets with full access; a worker waiting for an approval only the user can give just stalls.
- Keep exactly one background wait for results running at a time: its exit wakes you on the next event (`dg wait A B` returns when the first of them is ready, so re-arm it for the rest), and a second one only duplicates results. A forgotten second wait hands you an old event later, which is easy to misread as a new one.
- Delegate operations too (environment setup, long jobs on an allocation, debugging their failures), with the `ops` role; keep decisions and the overall view for yourself, and read results, not generated files.
- Tell overseers to cancel a child that shows no progress for about 30 minutes and do the piece themselves: free-model children have hung for over an hour without a result while the parent waited.
- Check that `config.local.toml` still parses (and `dg doctor` passes) right after editing it: an invalid local config makes every dg call fail, including running workers' calls to their children.
- Check a task's status before closing its worker: closing cancels whatever it is still running.
- Start a fresh worker after about five tasks in one thread, and pass context through files rather than thread history. Every tool call re-reads the whole thread (cached input was about 99% of tokens in one long project), and long threads degrade: a glm54 worker answered its eighth task with nonsense.
- Do not have a worker babysit a multi-hour run inside its own turn: polling burns tokens on re-reads, and glm twice ended its turn while its run continued. Let the worker start the run, wait for it from the orchestrator's side with a cheap shell loop, then hand the finished outputs to a worker to analyze.
- dg keeps each task's token counts, wall time and tool calls next to its result; use them to compare targets per kind of task, and treat its dollar figures for free or cached-heavy targets as upper bounds.
- A worker can start its own workers only if you allow a deeper tree when you start it; its children count toward the same running limit as everything else in your tree. Permission alone is rarely used: say in the brief how to split the work. An overseer that split four questions across free children and re-read their citations itself worked well.
- To watch a `worker` live, open a tmux pane with `tmux split-window -h "dg watch WORKER_ID; read"`.
- Whole-codebase reviews: one reviewer per angle with the codebase-reviewer role, alternating two model families on a pinned snapshot, using the repository's own list of angles where it has one. Verify every high-severity claim against the code yourself before reporting, merge the reports into one ranked summary, and let the user decide group by group. One such round found real invariant violations and several hundred lines of dead code that day-to-day work had missed.
- Read-only work (reviews, audits): dg enforces no read-only level, so give the worker full access and say in the brief that it must not edit anything; a level that asks for approval stalls it at its first shell command. A target that inherits the orchestrator's permissions (such as `astra`) cannot get full access from a session in plan mode or one that asks for approval; start it after leaving plan mode, or use a target pinned to full access (such as `neon`).
