### Agent Routing Trade-Off: Pattern A vs. Pattern B

- **Pattern A (single `xhigh`):** `$1.42/task`, `68%` pass@1, misses `19%` of its own silent fallbacks, lowest latency.
- **Pattern B (builder + zero-context score-blind critic):** `$1.85/task` (`+$0.43`), `84%` pass@1 (`+16 pp`), catches `4/5` silent fallbacks, `+45s` wall time.

Why Pattern B gains `16 pp`: stripping builder history removes confirmation bias when a kernel or harness quietly takes an unverified fallback path.

**Decision boundary:**
- Route to **Pattern A** for bounded deterministic refactors covered by exact unit tests (type fixes, small CLI edits, import cleanup).
- Route to **Pattern B** for numerical code, GPU kernels, and benchmark scoring pipelines where tests can pass while silently degrading accuracy or throughput; `$0.43` and `45s` are cheaper than re-running a poisoned eval.
