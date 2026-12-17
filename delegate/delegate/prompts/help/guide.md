Delegation guide.

`dg capabilities` lists targets, limits, delivery and orchestrator_scratch for brief files. Verbose output includes notes and config paths. `dg models` lists models for ad-hoc launches.

`dg start TARGET` starts a worker with the brief from stdin or a file and no parent history. dg stores each brief with its task. Multiple targets start one worker each in a group.

`dg wait` collects ready events or waits for the next. `dg ls` lists tasks; `dg group NAME` shows a group digest. `dg status ID` reads one task; `dg messages ID` prints worker messages. `dg watch ID --pane` follows events in tmux without collecting the result.

`dg answer ID` replies to a question. Approvals require a user terminal. `dg queue ID` queues a follow-up; `dg steer ID` adds input to a running task. `dg cancel ID` stops one task. `dg close ID` stops the worker and cancels running and queued tasks.

Workers receive DG_TARGET (empty for ad-hoc launches), DG_HARNESS, DG_MODEL, DG_THREAD_ID, DG_TASK_ID and DG_SCRATCH. Group scratch folders share a parent per orchestrator and group.
