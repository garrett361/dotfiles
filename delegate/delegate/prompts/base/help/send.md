Send a follow-up from stdin or --brief-file FILE. The default --delivery queue starts a new task and returns its id immediately. On busy threads, it runs after the current task.

--delivery steer reports steered for a mid-turn redirect or prompt for a new prompt after the previous one settled. It cannot change the output schema.

Use --adopt to take over an orphan. Reuse --request-id ID in this thread to recover the original task ID and outcome.

Repeat --brief-file to join files with a blank line. Use --output-schema FILE for a new task needing structured output. Schemas do not carry over.
