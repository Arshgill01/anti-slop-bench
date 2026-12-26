| Rank | Model | ELO | 95% CI | W / L / T | Matches |
|---:|---|---:|---|---|---:|
| 1 | `baseline/craft_authored` | 2777.6 | [2750.2, 2803.3] | 75.5 / 14.5 / 27 | 90 |
| 2 | `baseline/craft_minimal` | 2766.0 | [2741.2, 2792.3] | 74.5 / 15.5 / 27 | 90 |
| 3 | `baseline/borderline_decoy` | 1047.2 | [1021.3, 1072.3] | 30.0 / 60.0 / 0 | 90 |
| 4 | `baseline/slop_control` | -590.8 | [-623.1, -550.8] | 0.0 / 90.0 / 0 | 90 |

- **Judge Diagnostics:** flip_rate=0.56%, first_slot_bias=+0.0016, Cohen's kappa=0.9446, Krippendorff's alpha=0.9449
- **Calibration Audit:** PASS (craft-vs-slop ELO margin: +3356.8, flip_rate 0.56% <= 25.00%)
