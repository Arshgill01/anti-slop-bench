# anti-slop-bench

An open, reproducible [`inspect_ai`](https://github.com/UKGovernmentBEIS/inspect_ai) benchmark measuring **UI craft** and **technical prose anti-slop** across frontier models.

Instead of vague aesthetic vibes, `anti-slop-bench` pairs **deterministic telemetry** (Playwright `1440×960` / `390×844` DOM measurements + regex/structural prose slop detectors) with a **two-stage blind judge protocol** (first-click prediction, 40/25/20/15 rubric, placeholder-noun test, mandatory deletion count, and position-swapped `A/B` + `B/A` pairwise comparisons ranked via Bradley-Terry MLE ELO).

## Benchmark Tracks (15 Real-World Tasks)

- **Track A — UI Craft (`8` tasks):** Single-file self-contained HTML tools with concrete domain data and inconvenient edge cases (Indian document-mismatch compliance triage, GPU roofline post-mortem viewer, Jira RFC blast-radius approval sheet, minimalist offline PDF chapter reader, 24-bit TUI spec workbench, campaign attribution debugger, deterministic diff/changelog triage, server incident runbook).
- **Track B — Technical Prose (`7` tasks):** Proof-backed technical communication without LLM-ism cadence (kernel optimization X post from raw ablation logs, upstream PyTorch/Triton bug issue, PR review on silent precision leak, competition post-mortem executive verdict, technical DM pitch, CLI README quickstart, architecture trade-off memo).

## Rubric Weights (`ui-craft` Independent Review Card)

| Dimension | Weight | Test |
|---|---:|---|
| First Action | 40 | Can a stranger start the correct task without a tour? |
| Coherence | 25 | Do selection, details, effects, and recovery refer to the same object? |
| Restraint & Anti-Slop | 20 | Placeholder-noun test, mandatory deletions, zero template chrome |
| Asset Fit | 15 | Composition, typography, whitespace balance, contrast at actual viewport sizes |

## Quick Start

```bash
# Offline Tier-0 tests ($0 API spend)
PYTHONPATH=src pytest -v

# Run inspect_ai tasks (with inspect-ai installed in venv)
uv run --with inspect-ai inspect eval src/anti_slop_bench/inspect_tasks.py@anti_slop_prose --model mockllm/model
```
