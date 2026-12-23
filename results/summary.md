| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| dense | 10 | 89.65 ± 0.23 | [89.49, 89.81] | 67 | 0 | 88.20 / 84.73 |
| lowrank | 10 | 79.05 ± 0.98 | [78.35, 79.75] | 67 | 0 | 75.18 / 67.02 |
| wht | 10 | 88.71 ± 0.13 | [88.62, 88.80] | 67 | 0 | 85.96 / 83.27 |
| wht2 | 10 | 88.79 ± 0.22 | [88.63, 88.95] | 68 | 0 | 86.44 / 83.42 |

Difference vs `dense` (accuracy points; Welch; Holm over 3 comparisons; TOST margin ±1.0 pp)

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| wht | -0.94 | [-1.11, -0.76] | -5.07 | 0.0000 | 0.0000 | 0.2255 | no |
| wht2 | -0.86 | [-1.07, -0.65] | -3.83 | 0.0000 | 0.0000 | 0.0868 | no |
| lowrank | -10.60 | [-11.30, -9.89] | -14.95 | 0.0000 | 0.0000 | 1.0000 | no |
