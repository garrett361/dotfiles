Preview or delete inactive state on this host. All subcommands are dry runs unless --apply is given.

  dg gc threads [--older-than 14d] [--apply]  inactive threads and task folders (units s, m, h, d); running threads are never deleted
  dg gc scratch [--apply]                     scratch files of settled tasks, keeping their records
  dg gc metrics --older-than D [--apply]      local dated metrics files before the cutoff; undated files are kept.
