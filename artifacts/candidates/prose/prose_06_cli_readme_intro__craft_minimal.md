# t3-agents

Local Python CLI for controlling T3 Code agent threads from scripts and bots.

- **Commands:** `spawn`, `show`, `wait`, `send`, `list`
- **Output:** machine-readable JSON plus T3 Code deep links
- **Non-goals:** local-only over loopback; no cloud relay, no hosted queue, no remote auth daemon

## Usage
```bash
pip install t3-agents
t3-agents spawn /repo/app "Audit DOM overflow on 390px"
t3-agents wait thr_01J9X && t3-agents show thr_01J9X
```

Pipe any command into `jq` to extract `.thread_id`, `.status`, or `.deep_link`. Use `t3-agents send` to queue follow-up prompts and `t3-agents list` to dump active threads.
