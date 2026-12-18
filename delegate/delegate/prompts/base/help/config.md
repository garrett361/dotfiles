Check your config: refuse literal keys, missing variables and invalid values, and warn on values that look like credentials.

A `proxy` `route` starts on demand. The harness determines the translation (agy: Gemini to OpenAI chat completions).

Routes accept prices = "upstream" to read per-token pricing from their upstream model list, cached for five minutes, or a path to a local TOML price table in USD per million tokens. Missing upstream prices remain unpriced unless the worker reports a cost.

limits.idle_close_s defaults to 3600 seconds. Nested work can delay idle shutdown.

Set limits.stall_s (default 600 seconds) to warn when a running worker is silent. A target's stall_s overrides this interval. Values must be positive and finite. Waiting for an answer or approval does not count as worker silence. A stall notice names the delegated tasks the worker is still waiting on, with how long each was last active, when there are any.

Set metrics_dir to store private append-only measurements outside the default state folder; DG_METRICS_DIR overrides it. Run dg stats --help --verbose for the files, schema and aggregate columns.
