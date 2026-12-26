# t3-agents

`t3-agents` is a small Python CLI that talks to your local T3 Code server over loopback HTTP so shell scripts, CI hooks, or external bots can automate coding-agent threads (`spawn`, `show`, `wait`, `send`, `list`). Every command returns structured JSON along with a clickable deep link to the thread in your desktop UI.

**Scope limits:** `t3-agents` is strictly local-only. It has no cloud relay, stores no credentials remotely, and requires a running T3 Code instance on the same machine.

## Quickstart
```bash
pip install t3-agents
TID=$(t3-agents spawn -p /repo/app -m "Run pytest and fix failing imports" | jq -r .thread_id)
t3-agents wait "$TID" && t3-agents show "$TID"
```

Use `t3-agents send "$TID" "Follow up"` to append a message or `t3-agents list` to inspect active threads as JSON.
