# t3-agents

`t3-agents` is a small Python CLI wrapping T3 Code's local server so shell scripts or external bots can spawn, inspect, send messages to, and wait on coding-agent threads. It exposes five commands (`spawn`, `show`, `wait`, `send`, `list`) that emit JSON output with thread state and `t3://` deep links into the local desktop client.

## Non-Goals

`t3-agents` is local-only and communicates strictly over localhost. It provides no cloud relay or remote agent daemon; if the local T3 Code server is not running, commands exit non-zero immediately.

## Usage

```sh
tid=$(t3-agents spawn --cwd . --prompt "Fix failing auth tests" | jq -r '.id')
t3-agents send "$tid" --message "Add a regression test for expired tokens"
t3-agents wait "$tid" --timeout 300 | jq '{status, deep_link}'
```
