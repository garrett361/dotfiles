Delete old thread and task folders on this host.
--older-than 14d keeps anything newer (units s, m, h, d); running threads are never deleted.

Use --scratch to clear scratch files of settled tasks while keeping their records.
Use --metrics --older-than DURATION to list local dated metrics files before the cutoff; add --apply to delete. Undated files are kept.
