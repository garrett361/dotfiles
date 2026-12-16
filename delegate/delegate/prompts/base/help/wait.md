Wait until the tasks settle or one asks something, then print each result whole or as a pointer; a task that settled without a final message says so with its last recorded activity. On timeout the tasks keep running; follow next.
--any drains ready events; --timeout S stops waiting after S seconds (exit code 4).
Exit codes: 0 completed, 1 failed, cancelled or interrupted, 3 waiting on a question or approval, 4 timed out, 5 refused.

By default, return every currently ready result, question, approval or stall notice among the selected tasks, or block for the next event. Without task IDs, select your outstanding tasks. CLI --all and MCP any=false wait for all tasks, returning early on a question, approval or stall notice.

Use --group NAME to select the members of your named group.

--fields a,b prints each settled task as a pointer plus those top-level fields of its structured result, instead of the result; dg status ID prints the result whole.
