# Delegation preferences

Read this before your first delegation. Target names refer to `config.toml`.

## Which target for what

- `astra`: implementation (runs the tests, commits in a worktree you give it) and correctness reviews. Strongest all-round worker.
- `neon`: design and structural-safety reviews, and drafting prose. Paid per token, so prefer it for work that needs it. It runs shell commands unattended only when the task's mode allows full access; for read-only work, tell it to use file tools.
- `glm`: careful, free reviews and re-checks; slower than `flash`.
- `flash`: free and fast; good at verifying work against a numbered list with file and line evidence, and at simplification reviews. When asked to shorten text it can cut too much: name what must stay.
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
- If the user will be away, use targets or modes that run unattended (full access); a worker waiting for an approval only the user can give just stalls.
- A pattern worth considering for multi-part implementation (not a template): one integration branch with its own worktree and a single integrating agent; each implementer works on a sibling branch in its own worktree (`git tree branch` where available) and reports its commits; the integrator merges only reported commits and runs the full gate in the integration worktree; reviewers read a pinned snapshot (`git archive <commit>`), never a live worktree; one writer per branch at any time.
- Implementation tasks: pass a small `--output-schema` asking for the commits (sha and subject), the gate command and its result, and any deviations, so every worker reports the same fields and the digest can show them.

## Local environment

Set `DG_PI_URL`, `DG_PI_TEAM_HEADER`, `DG_GLM_MODEL`, `DG_FLASH_MODEL`, `PRIME_API_KEY` and `PRIME_TEAM_ID` in the local environment; keep their values outside this repository. Missing variables make the affected targets unavailable. Run `dg config check` and `dg capabilities` after setting them. The translator route reads upstream prices. `neon`, `glm` and `flash` pin full access, and `glm` and `flash` default to `max` effort; individual delegations may override effort.
