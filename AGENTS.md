# anti-slop-bench — Agent Operating Contract

## Mission
Build a reproducible, `inspect_ai`-native benchmark that measures **UI craft and technical prose restraint**—separating genuinely authored work from generic SaaS templates and LLM-ism prose slop—using:
1. **Deterministic DOM & Prose Slop Telemetry** (non-LLM signals: mobile overflow, dead whitespace, gradient/emoji/buzzword bloat, `"Not X. Y."` antithesis cadence, 3-beat triads, banned AI vocabulary, concrete evidence density).
2. **Blinded Multimodal & Pairwise Judging** (screenshots at `1440x960` + `390x844` ONLY—never source code—scored on the 40/25/20/15 First-Action / Coherence / Restraint / Asset-Fit rubric, plus position-swapped `A/B` and `B/A` pairwise comparisons to measure and cancel order bias).
3. **Statistical Rigor** (Bradley-Terry MLE ELO with 1,000-resample bootstrap 95% CIs, position-bias flip rate, Cohen's κ / Krippendorff's α inter-judge agreement, and calibration controls that must cleanly separate human-grade craft from deliberate slop).

## Hard Invariants (Non-Negotiable)
1. **Screenshots only for UI judges.** A blind UI judge MUST receive ONLY the rendered desktop/mobile captures, the stranger's task prompt, and zero source code, zero author/model identity, and zero prior verdicts.
2. **Position-swapped pairwise protocol.** Every pairwise comparison `(A, B)` MUST also run `(B, A)` with anonymized labels (`Candidate 1` / `Candidate 2`). Order-flip rate MUST be reported honestly—never silently dropped.
3. **Calibration control gate.** Both deterministic detectors and LLM judges MUST pass calibration checks: cleanly separating deliberate slop controls from high-restraint reference artifacts.
4. **8 GB M1 MacBook Air safety.** Always launch headless Chromium serially (max 1 browser process at a time), reuse system Chrome (`channel="chrome"`) when available to avoid extra browser binaries, and always close `browser` / `context` in `finally` blocks.
5. **Anti-slop self-test.** The generated HTML/SVG leaderboard report (`report.py`) MUST pass `anti-slop-bench`'s own DOM telemetry check (zero horizontal overflow at `390x844`, zero external CDNs, zero generic template buzzwords).
6. **Provider rule.** Stick strictly to Antigravity Neon (`xhigh`) for agent threads; do not rely on unconfigured API keys for Tier-0 CI tests (`pytest` must pass 100% offline with `$0` spend).

## Lane Ownership (Zero File Overlap)
- **`lane/inspect-tasks-playwright`**: `src/anti_slop_bench/inspect_tasks.py`, `src/anti_slop_bench/dom_capture.py`, `src/anti_slop_bench/prose_detectors.py`, `src/anti_slop_bench/tasks_catalog.py`, `tests/test_inspect_and_dom.py`.
- **`lane/candidate-corpus-generator`**: `src/anti_slop_bench/generate.py`, `artifacts/candidates/` (real multi-profile candidate corpus across all 15 tasks: high-restraint, minimalist editorial, borderline decoy, and calibration-slop controls), `tests/test_candidates.py`.
- **`lane/blind-judge-elo-report`**: `src/anti_slop_bench/judge.py`, `src/anti_slop_bench/ranking.py`, `src/anti_slop_bench/report.py`, `tests/test_judge_and_report.py`.

## Tier-0 Verification Command
```bash
PYTHONPATH=src pytest -v
```
