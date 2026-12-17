Delegate work to other coding agents.

1. `dg capabilities` - list ready targets and limits.
2. `dg delegate TARGET --title SHORT` - launch a task (brief on stdin or `--brief-file`).
3. `dg wait` - collect the next result, question, or approval (`--group G --all` for a group).
4. `dg send ID` - follow up on a worker thread; `dg answer ID` - reply to a question.
5. `dg ls` / `dg status ID` / `dg cancel ID` - inspect or stop tasks.

Use `--help --verbose` for the full guide, or `dg CMD --help` for command flags. Every command supports `--json`.
