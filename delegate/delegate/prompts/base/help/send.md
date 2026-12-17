Queue a follow-up task from stdin or --brief-file FILE and return its id immediately. On busy threads, it runs after the current task.

Use --adopt to take over an orphan. Reuse --request-id ID in this thread to recover the original task ID and outcome.

Repeat --brief-file to join files with a blank line. Use --output-schema FILE for a new task needing structured output. Schemas do not carry over.
