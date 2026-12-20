# Development ablation summary

| Configuration | Log loss | Accuracy | Macro F1 | Swap consistency | Mean TV | ECE | Latency (median ms / 8) |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 1.065031 | 43.19% | 0.4289 | 56.81% | 0.103768 | 0.0409 | 32.28 |
| E2 | 1.053433 | 44.88% | 0.4484 | 100.00% | 0.000000 | 0.0170 | 65.04 |
| E3 | 1.061125 | 43.71% | 0.4311 | 60.84% | 0.091115 | 0.0450 | 32.36 |
| E4 | 1.049112 | 45.50% | 0.4550 | 100.00% | 0.000000 | 0.0230 | 64.97 |
| M3 | 1.041027 | 46.69% | 0.4582 | 70.11% | 0.097331 | 0.0139 | 9.69 |
| M3 symmetric | 1.033147 | 48.21% | 0.4719 | 100.00% | 0.000000 | 0.0164 | 14.74 |
| M0 reference | 1.098612 | 34.93% | 0.1726 | — | — | — | — |
| M1 reference | 1.097201 | 34.93% | 0.1726 | — | — | — | — |
| M2 reference | 1.048005 | 45.28% | 0.4438 | — | — | — | — |

Negative log-loss differences favor the intervention. All E1–E4 comparisons reuse two underlying checkpoints; only E3 was newly trained. Symmetric inference averages probabilities across the two orientations.
- Ordinary augmentation: loss change -0.003906 (95% paired CI [-0.009615, +0.001399]); consistency change +4.03%; TV change -0.012654.
- Standard symmetrization: loss change -0.011598 (95% paired CI [-0.016261, -0.006889]); consistency change +43.19%; TV change -0.103768.
- Augmented symmetrization: loss change -0.012013 (95% paired CI [-0.016586, -0.007557]); consistency change +39.16%; TV change -0.091115.
- Combined intervention: loss change -0.015919 (95% paired CI [-0.022057, -0.010157]); consistency change +43.19%; TV change -0.103768.
- Combined versus M3: loss change +0.008085 (95% paired CI [-0.003263, +0.019440]); consistency change +29.89%; TV change -0.097331.

Augmentation reduced mean TV, with paired 95% CI [-0.015402, -0.010017], while the directional position A effect increased from +0.035580 to +0.049364. The ordinary loss CI includes zero. Both symmetric loss intervals and the combined loss interval exclude zero; the combined-versus-M3 interval includes zero. M3 symmetric has the lowest observed log loss.
Measured symmetric latency multipliers: E2/E1 2.02x; E4/E3 2.01x; M3 symmetric/M3 1.52x. Evaluation-sample uncertainty and training-seed variability are distinct limitations.
Symmetric maximum TV: E2 0, E4 0. This is a construction-level property and does not establish learned invariance.
On human-decisive unequal-length comparisons, the longer-response predicted-win rate changes from 47.82% (E1) to 47.31% (E3) and 50.55% (E4), versus human rate 61.08%. These are observational patterns.
For verbosity and full class metrics, see bias_evaluation.md. No held-out test or calibration data were accessed. The selected two-epoch budget remains frozen. Calibration and held-out evaluation require approval.
