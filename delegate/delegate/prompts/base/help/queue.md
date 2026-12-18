Queue a follow-up task from stdin or --brief-file FILE and return its id immediately. On busy workers, it runs after the current task. After an idle stop or dg close, the harness must support resume and have a saved session ID.

Use --adopt to transfer an orphan to the caller. Repeating --request-id ID with the same payload replays the original task ID and outcome when recorded.

Repeat --brief-file to join files with a blank line. Use --output-schema FILE for a new task needing structured output. Schemas do not carry over.
