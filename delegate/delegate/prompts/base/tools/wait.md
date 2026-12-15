Wait until the tasks settle or one asks something; `any` returns when the first is ready. `timeoutMs`: default 30000, at most 45000. On timeout the tasks keep running: with `next`, end your turn; without, call again. A result already delivered to you comes back without its `summary`; read it with `task_status`.

Without task IDs, wait for the next event among your outstanding tasks. CLI --any returns on the first event; --all waits for all tasks but returns early on any question or approval. MCP any=true selects the first event and any=false selects all.
