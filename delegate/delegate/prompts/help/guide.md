A worker (WORKER_ID `a1b2`) has numbered tasks (TASK_ID `a1b2.1`, `a1b2.2`, ...).

`dg capabilities` lists targets, limits, delivery and orchestrator_scratch for brief files. Verbose output includes notes and config paths. `dg models` lists models for ad-hoc launches.

`dg start TARGET` starts a worker with the brief from stdin or a file and no parent history. dg stores each brief with its task. Multiple targets start one worker each in a group.

`dg wait` collects ready events or waits for the next. `dg ls` lists tasks; `dg group NAME` shows a group digest. `dg status TASK_ID` reads one task; `dg messages TASK_ID` prints worker messages. `dg watch WORKER_ID --pane` follows events in tmux without collecting the result.

`dg answer WORKER_ID` replies to a question. Approvals require a user terminal. `dg queue WORKER_ID` queues a follow-up; `dg steer WORKER_ID` adds input to a running task. `dg cancel TASK_ID` stops one task. `dg close WORKER_ID` stops the worker and cancels running and queued tasks.

Workers receive DG_TARGET (empty for ad-hoc launches), DG_HARNESS, DG_MODEL, DG_THREAD_ID, DG_TASK_ID and DG_SCRATCH. Group scratch folders share a parent per orchestrator and group.
