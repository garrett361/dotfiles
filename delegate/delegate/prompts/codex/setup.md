Codex: add this rule to a file under ~/.codex/rules/ to allow dg outside the sandbox (managed policy can still restrict it):

```python
prefix_rule(pattern=["dg"], decision="allow")
```
