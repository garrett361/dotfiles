Read one `task` without consuming delivery. kind task_id status parent_worker_id? request_id? path. Exit 3 when a `task` awaits an answer or approval, 1 when a selected `task` ended failed, cancelled or interrupted.

Parent is always null. See dg wait --help --verbose for kinds, paths and --fields. No timeout record.
