---
name: delegate
description: Hand part of a task to another harness or model (codex, agy, claude, prime-agent) with the dg command, steer it, and collect its answer. Use when the user names a model or harness for part of the work ("have astra review", "ask neon"), or asks for a second opinion from another model family.
---

1. Run `dg capabilities --json`. It lists the targets with their notes, names your harness and its NOTES.md, and prints the config folder: before your first delegation, read that NOTES.md and the folder's README.md if it has one.
2. Map the user's words to target, count and effort ("two neon xhigh subagents" means two `dg delegate neon --effort xhigh` calls), or to a harness and model with `dg models --search TEXT`. Check `accepted_efforts` from `dg capabilities`: if the exact effort is not offered, pick the closest accepted value and tell the user. If the harness or model id is not unambiguous, ask the user with the candidates; never guess.
3. Write a self-contained brief: goal, relevant paths, constraints, what "done" means, and what to report back. The worker has none of your context. No secrets.
4. `dg delegate TARGET --title SHORT --brief-file FILE` (or the brief on stdin) prints a task id and how you will get the result. Add `--max-depth 2` only when the user asked for deeper delegation. Every command takes `--json`; on an error, run the command in its `next`.
5. Keep working. If results wake you, do not wait or poll; otherwise run the wait command `dg capabilities` gave you when you need results.
6. To redirect a running worker, pipe the text to `dg send ID --mode steer`. A send to a finished task starts a follow-up on the same worker and prints its new task id.
7. A worker waiting on a question: answer with `dg answer ID --option CHOICE` (or the text on stdin) if the user's instructions settle it; otherwise ask the user. Never try to approve permission requests; tell the user to run `dg approve ID` from their own terminal.
8. Check results against the code before relying on them. Report the outcome in a few lines with the task id. Do not paste whole results.

`dg status ID` shows one task in full, `dg cancel ID` stops it, and `dg ls` lists your tasks.

Improving this skill: when this skill, a harness's NOTES.md, a prompt template under delegate/delegate/prompts/, or dg itself turns out wrong, missing or awkward, suggest a concrete change to the user at a natural break: the proposed wording or code, and what exposed the gap. Edit only after the user approves, following delegate/AGENTS.md.
