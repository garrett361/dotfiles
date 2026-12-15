Check your config: refuse literal keys, missing variables and invalid values, and warn on values that look like credentials.

Routes accept prices = "upstream" to read per-token pricing from their upstream model list, cached for five minutes, or a path to a local TOML price table in USD per million tokens. Missing upstream prices remain unpriced unless the worker reports a cost.
