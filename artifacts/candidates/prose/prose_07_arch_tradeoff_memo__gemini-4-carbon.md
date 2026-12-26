## Brownfield Agent Execution: Single `xhigh` vs Builder + Score-Blind Critic

On brownfield benchmarks, our two execution patterns trade per-task cost and latency against silent-fallback detection:

- **(A) Single `xhigh` model end-to-end:** `$1.42/task`, `68%` pass@1; misses its own silent fallbacks `19%` of the time.
- **(B) Builder + zero-context score-blind critic:** `$1.85/task`, `84%` pass@1; catches `4/5` silent fallbacks and adds `+45s` latency.

A single model conditioned on its own debugging trace routinely rationalizes defensive `try/except` branches or reference shims that turn tests green while bypassing the target path. Running a zero-context, score-blind critic on the raw diff spends an extra `$0.43/task` and `+45s` to gain `+16 pp` pass@1.

**When (A) wins:** Small deterministic refactors (typed symbol renames or wire-format plumbing) where static typecheckers and unit tests fail loudly without masked degradation.

**When (B) pays for itself:** Numerical and benchmark code (custom GPU kernels or quantized training loops) where silent eager or FP32 fallbacks pass functional checks while invalidating throughput measurements.
