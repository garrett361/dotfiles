Delegation workflow.

1. Run `dg capabilities --json`. It lists the targets with their notes, names your harness and its NOTES.md, and prints the config folder: before your first delegation, read that NOTES.md and the folder's README.md if it has one. Skip any target with `ready: false`, or run its `next` command first.
2. Map the user's words to target, count and effort, or to a harness and model with `dg models --search TEXT`. If the harness or the model id is not unambiguous, ask the user with the candidates; never guess. Check accepted_efforts in capabilities before choosing --effort; if the exact value is not offered, pick the closest accepted value and tell the user. A count of two means `dg delegate TARGET TARGET --effort VALUE`.
3. Write a self-contained brief: goal, paths, constraints, done criteria, and what to report. Workers have none of your context and may not read your instruction files, so restate the rules that apply (for example, where heavy work may run on a shared cluster). For commits, ask workers to follow the repository's attribution rules. No secrets.
4. Write brief files in `orchestrator_scratch` from capabilities; dg stores each brief with its task. `dg delegate TARGET --title SHORT --brief-file FILE` (or the brief on stdin) prints a task id and how you will get the result. Add `--max-depth 2` only when the user asked for deeper delegation. Every command takes `--json` and `--help` (for its flags); on an error, run the command in its `next`.
5. Keep working. If results wake you, do not wait or poll: end your turn when no other work is left. Otherwise run `dg wait` with no ids, in the background if your shell allows; it drains all ready results, questions, approvals and stall notices, or waits for the next event.
6. Send follow-ups and re-checks to the worker’s own thread with `dg send ID`. To redirect a running worker, use `dg send ID --mode steer`. Each follow-up prints its new task id.
7. A worker waiting on a question: answer with `dg answer ID --option CHOICE` (or the text from `--brief-file FILE` or stdin) if the user's instructions settle it; otherwise ask the user. Never try to approve permission requests; tell the user to run `dg approve ID` from their own terminal.
8. Verify results against the code. Report the outcome in a few lines with the task id. Do not paste whole results. Workers record progress with `dg note TEXT`; the latest note appears in dg ls, dg status and dg watch, and rides along on that task's next question, approval, stall or failure notice.

`dg ls --all` marks threads whose owner has exited; `dg send ID` adopts one and resumes its conversation when the harness supports resume.

A target's effort is its default; --effort overrides it while keeping the target's note. A configured mode pins the target's runtime mode; otherwise it inherits the orchestrator's mode within configured limits. Check effective_mode in capabilities.

For isolated work, make a git worktree or archive yourself and pass `--cwd`. For fan-out, use `dg delegate T1 T2 --group G --output-schema SCHEMA`, then a reducer with `dg delegate TARGET --after ID1,ID2`, which receives its inputs' results. Wait for the whole group in one call with `dg wait --group G --all --fields F`. Group scratch lives at `groups/OWNER/G/ID/` under the state directory, one group folder per orchestrator, with its parent available for shared files; `dg ls --group G` prints that folder. Read the digest with `dg ls --group G --fields F`; `--fields F` picks fields of the output schema.

`dg status ID` shows a task; `dg cancel ID` stops it. `dg watch ID` follows a task's recorded events live from any shell without collecting its result, and `dg watch ID --pane` opens that view in a tmux pane beside yours and holds the final status until you press Enter.

Improving dg: when this guide, a harness's NOTES.md, a prompt template under delegate/delegate/prompts/, or dg itself turns out wrong, missing or awkward, suggest a concrete change to the user with proposed wording or code and what exposed the gap. Edit only after the user approves, following delegate/AGENTS.md.

`dg capabilities` and `dg usage` include the latest reported plan windows, overage and reset times per harness, with an observation timestamp; an absent value is unknown, and an old observation may no longer describe the plan.

Workers receive DG_TARGET, DG_HARNESS and DG_MODEL naming their configured target, worker harness and selected model; DG_TARGET is empty for an ad-hoc target. These describe the worker, not its orchestrator. When model ids are private, use DG_TARGET and DG_HARNESS for commit attribution. DG_THREAD_ID, DG_TASK_ID and DG_SCRATCH identify the worker thread, task and writable scratch folder.
