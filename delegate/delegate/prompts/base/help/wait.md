Wait until the tasks settle or one asks something, then print each result whole or as a pointer; a task that settled without a final message says so with its last recorded activity. On timeout the tasks keep running; follow next.
--any drains ready events; --timeout S stops waiting after S seconds (exit code 4).
Exit codes: 0 completed, 1 failed, cancelled or interrupted, 3 waiting on a question or approval, 4 timed out, 5 refused.

By default, return every currently ready result, question, approval or stall notice among the selected tasks, or block for the next event. Without task IDs, select your outstanding tasks. CLI --all and MCP any=false wait for all tasks, returning early on a question, approval or stall notice.

Use --group NAME to select the members of your named group.

Use --tree to also watch every task delegated under the selected tasks' threads, at any depth, through threads that already settled, picking up descendants that appear during the wait. It wakes when a nested task is blocked on a permission approval, or when one goes silent, unless that task is itself waiting on its own delegated tasks. Nested questions, failures, completions and notes do not wake the wait. Each nested notice includes that task's latest progress note if available. Each nested event prints one line naming the task, its parent thread, its target and what happened; an approval line names its request id, and only the user can decide it, from their own terminal, with dg approve ID --request R. A wake that includes a nested approval exits 3 exactly as a waiting direct task would, even beside a completed, failed, cancelled or interrupted direct result; nested stalls alone exit 0. A repeated wait does not repeat a notice, and a new silent interval is a new one. From a shell without a coding agent above it, --tree is refused.

--fields a,b prints each settled task as a pointer plus those top-level fields of its structured result, instead of the result; dg status ID prints the result whole.
