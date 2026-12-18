Preview or apply removals. One worker_id dry_run per inactive worker (threads), task_id dry_run per settled task (scratch), or path dry_run per dated JSONL file (metrics).

  dg gc threads [--older-than 14d] [--apply]  inactive workers and task folders (units s, m, h, d); empty worker folders reserve retired ids
  dg gc scratch [--apply]                     scratch files of settled tasks, keeping their records
  dg gc metrics --older-than D [--apply]      local dated metrics files before the cutoff; undated files are kept.
