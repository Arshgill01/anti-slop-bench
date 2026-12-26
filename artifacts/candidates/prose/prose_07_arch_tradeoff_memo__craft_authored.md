Across brownfield benchmark runs, splitting build and review beats a single frontier `xhigh` loop whenever silent failure modes are expensive.

| Pattern | Cost / task | pass@1 | Silent fallbacks | Latency delta |
|---|---:|---:|---|---:|
| A: Single `xhigh` | `$1.42` | `68%` | Misses `19%` of own fallbacks | baseline |
| B: Builder + blind critic | `$1.85` | `84%` | Catches `4/5` silent fallbacks | `+45s` |

The extra `$0.43` per task buys `+16 pp` pass@1 because a zero-context, score-blind critic does not inherit the builder's rationalization for a fallback branch or skipped check. Effective cost per passing task rises by only `$0.11` (`$2.09` at `$1.42 / 0.68` vs. `$2.20` at `$1.85 / 0.84`), a small price to eliminate manual debugging of the `19%` silent-fallback tail.

**Routing rule:** Use Pattern A for small deterministic refactors with strict unit-test oracles (renames, schema migrations, lint fixes) where `+45s` latency adds no signal. Default to Pattern B on numerical kernels, benchmark harnesses, and eval code where a passing exit code can hide precision or scoring drift.
