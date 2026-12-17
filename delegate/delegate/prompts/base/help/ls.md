List the tree of threads and tasks: roots newest first by thread creation, each thread's own tasks newest first before its child threads in start order, indented one level per displayed depth. A thread whose parent exists but is not in the listing is a root. A task with a missing ancestor record is unreadable and skipped. Each parent's subtree ends with a totals line: summed tokens, the number of unsettled tasks (starting, running or waiting), and the age of the latest activity. Each task row shows target, modes, status, age, start time, host, pending question and the latest progress note in ACTIVITY for unsettled tasks. --all includes every owner; from a plain shell every thread is listed.

Use --group NAME to select the members of your named group.

Group listings show a one-line digest per task. Use --fields a,b to select top-level structured result fields; long values are marked [truncated]; otherwise the digest includes the result’s first line.

Use --pending for your running tasks, open questions or approvals, and settled results awaiting delivery.
