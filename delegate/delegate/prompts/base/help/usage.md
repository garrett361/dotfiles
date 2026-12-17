Show token usage and cost: one total and one row per harness and model, over your delegation tree, or every thread with --all. The dg output breakdown reports estimated emitted tokens by command (an upper bound on what the caller kept), pushed deliveries, worker prompt sends and the MCP startup discovery estimate; when --group is set, it shows its broader scope. Use --verbose for all commands, models, mean characters and spill frequency.
Real cost counts api and metered billing; notional cost, for subscription billing, is kept apart. Turns with no price or incomplete counts are flagged.

Use --group NAME to select the members of your named group.

Use --session to include every delegation tree rooted in your orchestrator harness and session id, including earlier processes of the same session. It cannot be combined with --all or --group.

Reasoning counts are unknown when any turn did not report them. Reasoning cost uses the output token price and is already included in real or notional cost; do not add it again. The of-output column is reasoning tokens divided by output tokens, which already include reasoning. Unknown counts or prices and a zero output denominator produce null in JSON.
