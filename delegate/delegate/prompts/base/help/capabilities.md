List targets (harness, model, pinned mode, mode limit, effective mode, readiness from route health and sandbox probe only, default effort, accepted efforts, note) and the detected orchestrator with its wait command, for dg delegate. Short list; dg models finds others.
The orchestrator entry names your harness, detected runtime mode, the NOTES.md to read before your first delegation, whether results wake you (push) and the exact wait command to use.

The asks_questions flag reports whether a target can ask questions. The may_request_approval flag marks workers that can ask the user for permissions; it does not promise unattended execution in the selected mode.

The effective_mode reflects the current orchestrator and configured limits, or the target's pinned mode. An unavailable mode is null. Use accepted_efforts to choose --effort; effort_error means discovery failed and an effort override cannot be validated.

max_running is the task limit. Each target reports can_resume: whether an idle-closed worker session accepts a later follow-up. Explicitly closed threads stay closed. orchestrator_scratch is your private folder for brief files; dg gc removes it after your process exits and the age cutoff passes.
