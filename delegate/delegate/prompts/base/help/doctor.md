Report config issues first, then check each `target` for invalid settings, harness availability, login, `route` credentials, sandbox support and credential forwarding. Names are reported, never values. TARGET arguments limit the check; an unknown target is refused before any probe. Exit 0 when all selected `target`s are ready, 1 if any fail, 5 if the config cannot load. Use --verbose to include passing checks and harness details.

Set a `route`'s prices to "upstream" for prices from its model list or to a TOML file path for USD per million tokens.

limits.idle_close_s closes idle `worker`s after 3600 seconds by default. limits.stall_s warns after 600 seconds of silence by default, excluding waits for answers or approvals. A `target`'s stall_s overrides it.

DG_METRICS_DIR overrides metrics_dir (default metrics/ under the state directory). Private tasks/, turns/ and output/ directories (0700) hold <host>-YYYY-MM-DD.jsonl files (0600). Each line carries schema_version and identifiers, with timing, outcome, tokens and cost for tasks and turns, or character counts for calls, pushes and briefs. No prompts, results or tool arguments. Prune local files with dg gc metrics (see dg gc --help).
