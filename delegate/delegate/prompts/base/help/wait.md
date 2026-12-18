Collect ready observations. kind task_id? status? parent_worker_id? request_id? path? (JSON views or text/JSON results). Exit 3 for input, 1 for failure. Parent only for nested notices. Timeout adds a final record with five nulls and exits 4 unless input is open.

Without ids, select outstanding tasks. --all includes remaining snapshots on input, stall or timeout. --timeout takes seconds or s/m/h/d and never cancels. --tree also wakes on nested approvals and stalls. --fields a,b projects structured results to a JSON file.
