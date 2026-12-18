# Configuration

dg reads `config.toml` in `${XDG_CONFIG_HOME:-~/.config}/delegate/`. `DG_CONFIG_DIR` overrides that directory and `--config-dir` wins over both. An optional `config.local.toml` alongside it overrides individual keys recursively per machine. Run `dg doctor` to check the result.

String values and nested keys expand `$NAME` or `${NAME}` in memory after merging. An unset reference disables the affected `target` or `route` and its dependent `target`s. Elsewhere it invalidates the config.

## Top level

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `metrics_dir` | string | state directory's `metrics/` | Private metrics path. `DG_METRICS_DIR` takes precedence. Local JSONL files with timing, tokens and cost; no prompts, results or tool arguments. |

## `[targets.NAME]`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `harness` | string | required | Program to run (`agy`, `claude`, `codex`, `prime-agent`). |
| `model` | string | required | Model name the harness accepts. |
| `route` | string | `native` | Named `route` or the harness's own connection. |
| `options` | string table | empty | Harness-specific settings. |
| `effort` | string or integer | harness default | Reasoning effort. |
| `permissions` | string | inherited | Replace the parent permission bound within `limits.max_permissions`. |
| `note` | string | empty | Description in `dg capabilities`. |
| `stall_s` | number | `limits.stall_s` | Override the silence warning interval in seconds. |

## `[routes.NAME]`

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `kind` | string | `direct` | Use the harness's protocol. `proxy` translates agy to OpenAI Chat Completions. |
| `upstream` | string | none | HTTP(S) base URL, required for `proxy` or upstream prices. |
| `api_key_env` | string | none | Variable name holding the API key, e.g. `EXAMPLE_API_KEY`. Required for `proxy`. |
| `headers` | string table | empty | Extra upstream request headers. |
| `prices` | string | none | TOML path (USD per million tokens) or `upstream` to fetch from `/models`. |
| `models` | string table | empty | `proxy` only. Map each Gemini name agy accepts to its upstream model ID. |

## `[limits]`

Permission levels from lowest to highest are `approval-required`, `auto-accept-edits`, `auto` and `full-access`.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `max_permissions` | string | `auto` | Permission ceiling for all `worker`s. |
| `unknown_parent_permissions` | string | `auto` | Fallback when parent permissions are unknown. |
| `max_depth` | integer | 1 | Deepest delegation allowed, counting the root as zero. |
| `max_running` | integer | 8 | Maximum unfinished `task`s across the delegation tree. |
| `idle_close_s` | integer | 3600 | Seconds before closing an idle `worker`. |
| `stall_s` | number | 600 | Warn after this many silent seconds, excluding waits for answers or approvals. |
| `max_cost_usd` | number | unlimited | Block new delegations at this tree spend or if any turn is unpriced. |
