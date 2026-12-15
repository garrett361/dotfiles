Start one worker with only `task`. No parent history. `target`: a name from `capabilities`, or give `harness` and `model`; omitted, your own harness with its configured model. Keep `taskId` for `task_status`, `wait` and `task_cancel`. No secrets in `task`. `mode`: default 'async'; 'wait' only if this turn needs the result; a question or approval ends the wait. `timeoutMs`: mode 'wait' only, at most 45 s; a timeout does not cancel the worker. `runtimeMode`: omit unless the user asks for a supervised worker; narrow modes pause for human approval, not read-only; above yours is rejected. `interactionMode` 'plan' runs it in plan mode. `maxDepth` lets it delegate further, only when the user asked. `skills`: skills it should use. `outputSchema`: JSON Schema for a result it must return as data, read back as `output`. `clientRequestId`: reuse it to retry the same call; a new call gets a new key.

Set group to collect related tasks under an owner-scoped name.

Use after (CLI: --after ID,ID) to start only when every input settles, including failures and cancellations. Input results and manifest.json are written under the task scratch inputs folder.

Set a task deadline with --timeout DURATION (seconds, or s/m/h/d suffix), or taskTimeoutMs in MCP. It cancels the task when its lifetime reaches the limit, including time waiting for inputs.
