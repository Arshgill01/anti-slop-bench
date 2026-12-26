# t3-agents

`t3-agents` is a small Python CLI around T3 Code's local server. It lets shell scripts and external bots spawn, inspect, message, and wait on coding-agent threads through five subcommands: `spawn`, `show`, `wait`, `send`, and `list`. Each command supports JSON output and emits T3 Code deep links so callers can parse thread state programmatically or open the live session directly.

## Scope

- **Local-only:** Connects exclusively to a T3 Code server running on localhost.
- **No cloud relay:** Does not expose a hosted endpoint or proxy traffic off your machine.

## Usage

```sh
ID=$(t3-agents spawn --cwd . "Fix failing parser tests" --json | jq -r '.id')
t3-agents send "$ID" "Add a regression test for empty input"
t3-agents wait "$ID" --json
```
