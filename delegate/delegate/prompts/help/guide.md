A `worker` (WORKER_ID `neon.b`) has numbered `task`s (TASK_ID `neon.b.1`, `neon.b.2`, ...). Letters are unique across `target`s in the store.

`dg capabilities` reports limits and delivery. Its JSON file lists `target`s and gives orchestrator_scratch for briefs. With push, wait records arrive as conversation messages and `dg wait` is optional. With pull, call `dg wait`.

`dg start TARGET` starts a worker with the brief from stdin or a file and no parent history. dg stores each brief with its task. Multiple targets start one worker each in a group.

`dg wait` collects ready events or waits for the next. `dg ls` lists tasks; `dg group NAME` shows a group digest. `dg status TASK_ID` reads one task; `dg messages TASK_ID` prints worker messages. `dg watch WORKER_ID` follows events without collecting the result.

`dg answer WORKER_ID` replies to a question. Approvals require a user's controlling terminal outside any agent session, and dg counts any command with an agent in its process ancestry (including a `!` prompt command) as the agent. `dg queue WORKER_ID` queues a follow-up; `dg steer WORKER_ID` adds input to a running task. `dg cancel TASK_ID` stops one task. `dg close WORKER_ID` stops the worker and cancels running and queued tasks.

Workers receive DG_TARGET, DG_HARNESS, DG_MODEL, DG_THREAD_ID, DG_TASK_ID and DG_SCRATCH. Group scratch folders share a parent per orchestrator and group.

Records are TSV or --json JSON Lines. ? marks nullable fields. TSV escapes backslash, tab, CR and LF as `\\`, `\t`, `\r`, `\n` and raw `\N` means null. Read payloads from path. Exit 0 unless stated. Refusals on stderr carry kind subject? message next and exit 2 for usage or 5 otherwise. Records and refusals can mix. Exit 5 means some items were refused. Printed records succeeded.

Statuses are starting, running, waiting and the terminal values completed, failed, cancelled, interrupted.

Example `dg wait` record:

```text
result	neon.b.1	completed	\N	\N	/home/user/.local/state/delegate/tasks/b.1/result.txt
```
