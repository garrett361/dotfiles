Wait until the tasks settle or one asks something, then print each result whole or as a pointer. On timeout the tasks keep running; follow next.
--any returns when the first task is ready; --timeout S stops waiting after S seconds (exit code 4).
Exit codes: 0 completed, 1 failed, cancelled or interrupted, 3 waiting on a question or approval, 4 timed out, 5 refused.

Without task IDs, wait for the next event among your outstanding tasks. CLI --any returns on the first event; --all waits for all tasks but returns early on any question or approval. MCP any=true selects the first event and any=false selects all.

Use --group NAME to select the members of your named group.
