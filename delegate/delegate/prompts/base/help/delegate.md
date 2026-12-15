Start one worker with only the brief, read from stdin or --brief-file. No parent history. Keep the task id for dg status, dg wait and dg cancel. No secrets in the brief.
TARGET is a name from dg capabilities; or give --harness H --model M, picking the model id with dg models --search.
--title names the task; --role sets the worker's role (default general); --cwd is its working folder (default here).
--mode narrows the runtime mode; --plan runs it in plan mode; --effort VALUE overrides the target's reasoning effort; --max-depth counts the orchestrator as depth 0: the default 1 allows workers without sub-workers; 2 lets workers delegate once, when the user asked. The result reports the effective depth and maximum.
--skill NAME has it use a skill (repeatable); --output-schema FILE makes it end with JSON matching that JSON Schema.
--request-id ID makes a re-run return the same task instead of starting another.
--wait blocks until it settles or asks, and prints the result.

Use --group NAME to join an owner-scoped group.

Name several targets to validate them all before starting a task per target. One --effort applies to every target and must be accepted by each. They join --group NAME, or a group named after --title.

Repeat --brief-file to join files in argument order, separated by a blank line.

Use after (CLI: --after ID,ID) to start only when every input settles, including failures and cancellations. Input results and manifest.json are written under the task scratch inputs folder.

Set a task deadline with --timeout DURATION (seconds, or s/m/h/d suffix), or taskTimeoutMs in MCP. It cancels the task when its lifetime reaches the limit, including time waiting for inputs.

Use dg wait --timeout to bound only how long you wait without cancelling the task.

Use an effort listed by dg capabilities. The target's effort is the default; --effort overrides it. A configured target mode pins its runtime mode instead of inheriting the orchestrator's ceiling; --mode can narrow it. Check effective_mode in dg capabilities.

Write orchestrator brief files in orchestrator_scratch from dg capabilities; this private folder lives under the state directory and dg gc removes it after the orchestrator exits and the age cutoff passes.
