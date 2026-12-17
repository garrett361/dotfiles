Launch workers without waiting. Supply the brief on stdin or with --brief-file. No parent history. Keep the task id for dg status, dg wait and dg cancel. No secrets in the brief.
TARGET is a name from dg capabilities; or give --harness H --model M, picking the model id with dg models --search.
--title names the task; --role sets the worker's role (default general); --cwd is its working folder (default here).
--permissions narrows the target permissions; --plan requests planning, also inherited from a planning parent; --effort VALUE overrides the target's reasoning effort; --max-depth counts the orchestrator as depth 0: the default 1 allows workers without sub-workers; 2 lets workers delegate once, when the user asked. The result reports the effective depth and maximum.
--skill NAME has it use a skill (repeatable); --output-schema FILE makes it end with JSON matching that JSON Schema.
--request-id ID makes a re-run return the same task instead of starting another.

Use --group NAME to join an owner-scoped group.

Name several targets to validate them all before starting a task per target. One --effort applies to every target and must be accepted by each. They join --group NAME, or a group named after --title.

Repeat --brief-file to join files in argument order, separated by a blank line.

Use --after ID,ID to start only when every input settles, including failures and cancellations. Input results and manifest.json are written under the task scratch inputs folder.

Set a task deadline with --deadline DURATION (seconds, or s/m/h/d suffix). It cancels the task when its lifetime reaches the limit, including time waiting for inputs.

Use dg wait --timeout to bound only how long you wait without cancelling the task.

Write orchestrator brief files in orchestrator_scratch from dg capabilities; this private folder lives under the state directory and dg gc removes it after the orchestrator exits and the age cutoff passes.
