Message a task's thread, reading the text from stdin. --mode auto starts an idle thread, steers a running turn, or queues. queue: new turn. steer: read between tool calls. restart: interrupt, restart. A send to a finished thread starts a new task and prints its id; when that task needs a new session and the worker's harness cannot resume one, dg refuses it before starting anything.

Use --brief-file FILE to read the message from a file.

Repeat --brief-file to join files in argument order, separated by a blank line.

--output-schema FILE makes the follow-up end with JSON matching that JSON Schema; it does not inherit the earlier task's schema.
