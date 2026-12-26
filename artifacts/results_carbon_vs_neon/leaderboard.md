| Rank | Model | ELO | 95% CI | W / L / T | Matches |
|---:|---|---:|---|---|---:|
| 1 | `baseline/craft_authored` | 2467.9 | [2435.6, 2502.6] | 120.0 / 30.0 / 56 | 150 |
| 2 | `baseline/craft_minimal` | 2464.6 | [2432.4, 2500.0] | 119.5 / 30.5 / 57 | 150 |
| 3 | `antigravity/gemini-4-carbon` | 2300.1 | [2263.1, 2337.2] | 93.5 / 56.5 / 45 | 150 |
| 4 | `antigravity/gemini-4-neon` | 2257.1 | [2218.2, 2294.4] | 87.0 / 63.0 / 44 | 150 |
| 5 | `baseline/borderline_decoy` | 557.2 | [529.8, 580.0] | 30.0 / 120.0 / 0 | 150 |
| 6 | `baseline/slop_control` | -1046.9 | [-1088.1, -995.0] | 0.0 / 150.0 / 0 | 150 |

- **Judge Diagnostics:** flip_rate=1.78%, first_slot_bias=+0.0057, Cohen's kappa=0.9220, Krippendorff's alpha=0.9220
- **Calibration Audit:** PASS (craft-vs-slop ELO margin: +3511.5, flip_rate 1.78% <= 25.00%)
