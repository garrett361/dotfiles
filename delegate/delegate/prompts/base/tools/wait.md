Wait until the tasks settle or one asks something; `any` drains all ready events. `timeoutMs`: default 30000, at most 45000. On timeout the tasks keep running: with `next`, end your turn; without, call again. A result already delivered to you comes back without its `summary`; read it with `task_status`.

By default, return every currently ready result, question, approval or stall notice among the selected tasks, or block for the next event. Without task IDs, select your outstanding tasks. CLI --all and MCP any=false wait for all tasks, returning early on a question, approval or stall notice.
