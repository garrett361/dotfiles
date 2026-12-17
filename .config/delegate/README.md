# Delegation preferences

Read this before your first delegation. Target names refer to `config.toml`. Unpinned workers inherit up to full access from their parent, falling back to `auto` when its permissions are unknown.

## Which target for what

- `astra`: implementation (runs the tests, commits in a worktree you give it) and correctness reviews. A strong all-round worker.
- `neon`: design and structural-safety reviews, and drafting prose. Paid per token, so prefer it for work that needs it. It runs shell commands unattended only when the task has full access; for read-only work, tell it to use file tools. It needs its translator route: if a delegation naming neon is refused with `route_down`, run `dg route start pi` (it keeps running until `dg route stop pi`).
- `glm`: free; suits implementing a narrowly scoped plan, and re-checks. Its reviews often add a real finding, but its approval alone is a weak signal. A review takes about 20 minutes.
- `flash`: free; suits implementing a narrowly scoped plan, and verifying work against a numbered list with file and line evidence. As a reviewer it finds real defects but tends to propose fixes that add code where deleting would do. When asked to shorten text it can cut too much: name what must stay.
- When the user names none of these, choose from these notes; when the user's words are ambiguous, ask.

## Patterns that worked

- Reviews: fan out to `astra neon glm` as one group with a JSON output schema (verdict, critical, borderline), then a `flash` reducer with `--after` to merge them into one fix list. Read the digest and the fix list, not the raw reviews.
- Re-checks after fixes: `flash` or `glm`, given the fix list and the reviews.
- Follow-ups and fixes: send them to the same worker's thread with `dg send`, so it keeps its context.
- Give workers a snapshot or worktree of their own (`git archive` or `git worktree add`, then `--cwd`), never a worktree another agent is editing.
- Put every instruction in the brief; do not queue extra notes onto a running task.
- Briefs to `glm` or `flash` (prime-agent): add "Your final message is your reply; do not message other sessions." prime-agent workers otherwise sometimes try to message the sender or a sibling worker through prime-agent's own tool.
- Claude workers (such as haiku) sometimes refuse a follow-up or steer as an instruction that did not come from the user. Put everything in the first brief; if a follow-up is refused, start a new task with the full brief instead of rephrasing the steer.
- Have a large or fast implementation batch reviewed independently before building on it, and ask for tests built from recorded output of the real program whenever the code matches on another tool's messages: tests built on invented messages have passed while the fix never ran.
- If the user will be away, use targets with full access; a worker waiting for an approval only the user can give just stalls.
- A pattern worth considering for multi-part implementation (not a template): one integration branch with its own worktree and a single integrating agent; each implementer works on a sibling branch in its own worktree (`git tree branch` where available) and reports its commits; the integrator merges only reported commits and runs the full gate in the integration worktree; reviewers read a pinned snapshot (`git archive <commit>`), never a live worktree; one writer per branch at any time.
- Overseers (workers launched with `--max-depth 2`, so they can delegate once): brief the outcome, the hard rules and the report shape; leave decomposition, model choice, parallelism and review method to the overseer. Corrections reach its workers only through the overseer. An overseer can save its own context by handing a self-contained piece to a free target (bulky reading or summarizing, mechanical edits across many files, an extra review pass) while keeping design calls itself.
- Code changes: prefer a capable model to plan and review and a free one to implement a narrow plan. Ask the worker to run its own review passes on its diff before reporting (correctness and claims, then minimization and simplification), and review the result yourself as well.
- Implementation tasks: pass a small `--output-schema` asking for the commits (sha and subject), the gate command and its result, what the worker delegated and how it went, and any deviations, so every worker reports the same fields and the digest can show them.
