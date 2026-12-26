# t3-agents

`t3-agents` is a focused Python CLI wrapping T3 Code's local server so shell scripts and external bots can orchestrate coding-agent threads (`spawn`, `show`, `wait`, `send`, `list`) with clean JSON output and direct deep links — running strictly local-only with zero cloud relay.

Designed to elevate local automation workflows without daemon bloat, it gives shell pipelines a seamless interface that stays lighter, cleaner, and faster than manual UI polling:

```bash
pip install t3-agents
TID=$(t3-agents spawn /repo/app "Fix failing tests" | jq -r .thread_id)
t3-agents wait "$TID" && t3-agents show "$TID"
```

Use `t3-agents list` or `t3-agents send "$TID" "Check diff"` whenever you need structured local thread state in scripts.
