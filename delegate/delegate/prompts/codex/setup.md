Codex: add this rule to a file under ~/.codex/rules/ to allow dg outside the sandbox (managed policy can still restrict it):

```python
prefix_rule(pattern=["dg"], decision="allow")
```

For `dg mcp`, add this entry to ~/.codex/config.toml:

```toml
[mcp_servers.dg]
command = "dg"
args = ["mcp"]
default_tools_approval_mode = "approve"
```
