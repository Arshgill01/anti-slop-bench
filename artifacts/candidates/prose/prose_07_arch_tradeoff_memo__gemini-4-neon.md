### Execution Pattern Trade-off: Brownfield Benchmarks

| Pattern | Cost / Task | pass@1 | Silent Fallbacks | Latency |
| --- | --- | --- | --- | --- |
| A: Single `xhigh` end-to-end | `$1.42` | `68%` | Misses `19%` of its own | Baseline |
| B: Builder + zero-context score-blind critic | `$1.85` | `84%` | Catches `4/5` | `+45s` |

Pattern A shares one context window end-to-end, so the model frequently rationalizes its own silent fallbacks (such as dropping back to an unoptimized reference path) as passing work. Pattern B adds `$0.43/task` and `+45s` latency, but raises `pass@1` by `16 pp` because the critic audits the diff and logs cold, without the builder's rationale or score.

**Use Pattern A for small deterministic refactors:** symbol renames or straightforward API migrations where typecheckers and unit tests already catch regressions and `+45s` adds dead time.

**Use Pattern B for numerical and benchmark code:** custom kernels or evaluation harnesses where a silent fallback invalidates GPU spend and pollutes reported metrics. The extra `$0.43` and `45s` pay for themselves by catching 4 of 5 fallback bugs before results land.
