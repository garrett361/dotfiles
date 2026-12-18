Delegate work to other coding agents.

1. `dg capabilities` - list targets and limits.
2. `dg start TARGET` - return a TASK_ID such as `neon.b.1` for WORKER_ID `neon.b` (brief on stdin or `--brief-file`).
3. `dg wait` - collect the next result, question, or approval (`--group G --all` for a group).
4. `dg queue WORKER_ID` - follow up on a worker; `dg answer WORKER_ID` - reply to a question.
5. `dg ls` / `dg status TASK_ID` / `dg cancel TASK_ID` - inspect or stop tasks.

Use `dg --help --verbose` for the guide or `dg CMD --help --verbose` for full command help.

Use --json for JSON Lines instead of TSV. Read payloads at path.
