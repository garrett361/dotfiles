Return at the first ready event. kind task_id? status? parent_worker_id? request_id? path? Exit 3 when a `task` awaits an answer or approval, 1 when a selected `task` ended failed, cancelled or interrupted.

Without ids or a `group`, select outstanding `task`s at invocation. If none, print nothing and exit 0. --all waits for every selected `task` but returns early on a question, approval, stall or timeout, adding state records for the remaining unfinished `task`s.

--timeout takes seconds or s/m/h/d and never cancels. --tree also wakes on nested approvals and stalls, the only records with parent_worker_id. A Claude orchestrator can run dg wait as a background command and is woken when it exits.

kind determines path contents:
result: result.txt or result.json on success (--fields a,b projects JSON), otherwise failure.json with failure, detail, partial and rejected.
question: turn_id, text, choices and an answer command. Append --option CHOICE or pipe the reply on stdin.
approval: turn_id, action, detail and approve/deny commands to relay to the user.
stall: silent_s and waiting_on (task_id, age_s) relative to stall detection.
state: target, title, created_at and activity (null or kind, text, at in epoch seconds).
timeout: final record with five nulls, exit 4 unless a task awaits an answer or approval.
