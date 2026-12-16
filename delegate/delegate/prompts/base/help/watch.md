Follow one delegated task live from its recorded events: the header names the task, its target and harness, then each recent event and each newly appended one prints a local-time line for turns started and ended, tool calls with their summary, brief messages, steers and follow-ups, questions, approvals and failures. When the task settles, or its supervisor is provably dead, it drains the last events, prints the final status or lost with a dg status ID pointer, and exits; Ctrl-C exits quietly.

It only reads the task's recorded events and record: it never contacts the supervisor and never changes delivery or read state, so it works from any shell.

--json prints the header, each event as a JSON object and a final status object. --pane opens the same view in a new tmux pane split beside the current one and returns at once; outside tmux, run dg watch ID in another terminal.
