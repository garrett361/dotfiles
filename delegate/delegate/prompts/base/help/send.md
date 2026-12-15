Message a task's thread, reading the text from stdin. --mode auto starts an idle thread, steers a running turn, or queues. queue: new turn. steer: read between tool calls. restart: interrupt, restart. A send to a finished thread starts a new task and prints its id.

Use --brief-file FILE to read the message from a file.

Repeat --brief-file to join files in argument order, separated by a blank line.
