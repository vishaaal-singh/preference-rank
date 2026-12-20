# Bias and response-order evaluation

E1 ordinary standard, E2 symmetric standard, E3 ordinary augmented, E4 symmetric augmented. Only the 4,022 development comparisons were evaluated.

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

Swap consistency uses argmax after probability remapping, with deterministic lowest-index tie breaking. Symmetric probability averaging is in float64 after float32 softmax. Probability-level equality follows mathematically. Mapping a hard argmax from the swapped orientation can disagree when A/B tie exactly at the maximum, so the separate oriented-hard metric and tie counts are reported in the JSON.
TV is half the sum of absolute class probability differences. Position A effect is mean p_A minus q_B, i.e. original candidate A in the first slot versus the same candidate in the second slot. The both-candidates first-slot effect averages that contrast and q_A minus p_B. Positive values favor first slot on average; neither marginal A-win frequency nor the signed contrast alone establishes causal bias.

| Configuration | Median TV | P95 TV | Max TV | Position A effect | Both-candidate effect | Brier | Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 0.086145 | 0.239756 | 0.692704 | +0.035580 | +0.035193 | 0.6425 | 1.0207 |
| E2 | 0.000000 | 0.000000 | 0.000000 | +0.000000 | +0.000000 | 0.6344 | 1.0313 |
| E3 | 0.070771 | 0.230902 | 0.695123 | +0.049364 | +0.048953 | 0.6393 | 1.0129 |
| E4 | 0.000000 | 0.000000 | 0.000000 | +0.000000 | +0.000000 | 0.6317 | 1.0221 |
| M3 | 0.089684 | 0.199618 | 0.350939 | +0.009691 | +0.009345 | 0.6260 | 1.0263 |
| M3 symmetric | 0.000000 | 0.000000 | 0.000000 | +0.000000 | +0.000000 | 0.6208 | 1.0341 |

Per-class precision, recall, F1, full confusion matrices, mean probabilities, predicted frequencies, class-conditional position contrasts and exact tie counts are available in bias_metrics.json. ECE is top-label ECE with 15 equal-width confidence bins. Brier is mean sum of squared probability errors over all three classes. No calibration was fitted.

## Verbosity by original word counts

Signed difference d = ln((L_A+1)/(L_B+1)); inserted missing/blank markers are excluded using audit turn indices. Human rates, model rates and per-bin performance are in the aggregate JSON. All comparisons are observational.

| Configuration | Bin | n | Human A/B/tie | Mean model A/B/tie | Predicted A/B/tie | Loss | Accuracy | Macro F1 | Consistency | TV |
|---|---|---:|---|---|---|---:|---:|---:|---:|---:|
| E1 | < -1 | 456 | 24.6%/48.9%/26.5% | 26.8%/42.2%/31.1% | 13.6%/55.5%/30.9% | 1.0079 | 51.54% | 0.4597 | 70.61% | 0.11919 |
| E1 | [-1, -0.25) | 983 | 23.8%/43.4%/32.8% | 33.3%/34.2%/32.6% | 35.2%/35.5%/29.3% | 1.0736 | 42.22% | 0.4146 | 55.44% | 0.10071 |
| E1 | [-0.25, 0.25] | 1211 | 34.4%/31.5%/34.2% | 35.7%/30.3%/34.0% | 47.4%/21.1%/31.5% | 1.0842 | 39.72% | 0.3891 | 49.96% | 0.09834 |
| E1 | (0.25, 1] | 923 | 45.0%/25.1%/29.9% | 37.6%/28.8%/33.7% | 51.7%/18.2%/30.1% | 1.0779 | 41.93% | 0.3808 | 52.33% | 0.10339 |
| E1 | > 1 | 449 | 50.8%/24.9%/24.3% | 41.9%/24.6%/33.4% | 56.6%/11.4%/32.1% | 1.0261 | 48.78% | 0.4157 | 73.50% | 0.11022 |
| E2 | < -1 | 456 | 24.6%/48.9%/26.5% | 25.6%/41.4%/33.0% | 7.9%/57.9%/34.2% | 0.9755 | 52.85% | 0.4538 | 100.00% | 0.00000 |
| E2 | [-1, -0.25) | 983 | 23.8%/43.4%/32.8% | 30.9%/35.7%/33.4% | 18.9%/47.1%/34.0% | 1.0529 | 45.37% | 0.4218 | 100.00% | 0.00000 |
| E2 | [-0.25, 0.25] | 1211 | 34.4%/31.5%/34.2% | 32.8%/33.1%/34.1% | 30.3%/33.9%/35.8% | 1.0850 | 40.79% | 0.4073 | 100.00% | 0.00000 |
| E2 | (0.25, 1] | 923 | 45.0%/25.1%/29.9% | 36.1%/31.1%/32.9% | 45.8%/21.5%/32.7% | 1.0730 | 41.60% | 0.3924 | 100.00% | 0.00000 |
| E2 | > 1 | 449 | 50.8%/24.9%/24.3% | 43.4%/25.4%/31.3% | 62.1%/7.3%/30.5% | 1.0085 | 53.45% | 0.4453 | 100.00% | 0.00000 |
| E3 | < -1 | 456 | 24.6%/48.9%/26.5% | 25.4%/40.9%/33.8% | 15.6%/51.5%/32.9% | 0.9983 | 52.41% | 0.4756 | 76.97% | 0.09403 |
| E3 | [-1, -0.25) | 983 | 23.8%/43.4%/32.8% | 32.7%/33.1%/34.2% | 38.3%/28.3%/33.5% | 1.0720 | 40.49% | 0.4019 | 58.09% | 0.09131 |
| E3 | [-0.25, 0.25] | 1211 | 34.4%/31.5%/34.2% | 35.4%/29.8%/34.8% | 51.2%/14.7%/34.1% | 1.0888 | 40.88% | 0.3937 | 51.69% | 0.08889 |
| E3 | (0.25, 1] | 923 | 45.0%/25.1%/29.9% | 39.0%/27.4%/33.6% | 57.1%/11.6%/31.3% | 1.0672 | 43.23% | 0.3757 | 58.61% | 0.09216 |
| E3 | > 1 | 449 | 50.8%/24.9%/24.3% | 45.9%/22.6%/31.5% | 62.8%/6.9%/30.3% | 1.0141 | 50.56% | 0.4057 | 79.73% | 0.09158 |
| E4 | < -1 | 456 | 24.6%/48.9%/26.5% | 24.3%/42.0%/33.7% | 7.2%/57.7%/35.1% | 0.9689 | 55.04% | 0.4779 | 100.00% | 0.00000 |
| E4 | [-1, -0.25) | 983 | 23.8%/43.4%/32.8% | 29.9%/35.8%/34.3% | 18.6%/45.6%/35.8% | 1.0473 | 45.98% | 0.4286 | 100.00% | 0.00000 |
| E4 | [-0.25, 0.25] | 1211 | 34.4%/31.5%/34.2% | 32.4%/32.7%/34.9% | 30.3%/31.9%/37.8% | 1.0854 | 41.21% | 0.4111 | 100.00% | 0.00000 |
| E4 | (0.25, 1] | 923 | 45.0%/25.1%/29.9% | 36.4%/30.0%/33.6% | 45.7%/19.2%/35.1% | 1.0669 | 42.36% | 0.3962 | 100.00% | 0.00000 |
| E4 | > 1 | 449 | 50.8%/24.9%/24.3% | 44.3%/24.0%/31.8% | 64.1%/5.6%/30.3% | 1.0001 | 52.78% | 0.4263 | 100.00% | 0.00000 |
| M3 | < -1 | 456 | 24.6%/48.9%/26.5% | 21.8%/48.5%/29.6% | 7.2%/73.7%/19.1% | 0.9865 | 53.73% | 0.4334 | 79.82% | 0.09718 |
| M3 | [-1, -0.25) | 983 | 23.8%/43.4%/32.8% | 29.4%/40.0%/30.6% | 21.3%/56.1%/22.7% | 1.0415 | 45.68% | 0.4146 | 71.82% | 0.09674 |
| M3 | [-0.25, 0.25] | 1211 | 34.4%/31.5%/34.2% | 35.2%/33.4%/31.4% | 40.8%/34.8%/24.4% | 1.0727 | 42.77% | 0.4251 | 61.93% | 0.09898 |
| M3 | (0.25, 1] | 923 | 45.0%/25.1%/29.9% | 40.9%/28.2%/30.8% | 62.8%/14.0%/23.2% | 1.0414 | 46.15% | 0.4021 | 68.26% | 0.09673 |
| M3 | > 1 | 449 | 50.8%/24.9%/24.3% | 50.7%/19.9%/29.3% | 78.0%/3.6%/18.5% | 1.0092 | 53.45% | 0.3974 | 82.41% | 0.09555 |
| M3 symmetric | < -1 | 456 | 24.6%/48.9%/26.5% | 21.4%/48.7%/29.9% | 6.6%/77.2%/16.2% | 0.9781 | 54.39% | 0.4325 | 100.00% | 0.00000 |
| M3 symmetric | [-1, -0.25) | 983 | 23.8%/43.4%/32.8% | 29.0%/40.4%/30.6% | 17.0%/62.6%/20.4% | 1.0259 | 49.03% | 0.4364 | 100.00% | 0.00000 |
| M3 symmetric | [-0.25, 0.25] | 1211 | 34.4%/31.5%/34.2% | 34.5%/34.0%/31.5% | 37.9%/37.1%/25.0% | 1.0693 | 43.60% | 0.4347 | 100.00% | 0.00000 |
| M3 symmetric | (0.25, 1] | 923 | 45.0%/25.1%/29.9% | 40.5%/28.7%/30.9% | 63.4%/15.5%/21.1% | 1.0383 | 47.24% | 0.4135 | 100.00% | 0.00000 |
| M3 symmetric | > 1 | 449 | 50.8%/24.9%/24.3% | 50.5%/20.5%/29.0% | 80.6%/4.5%/14.9% | 0.9968 | 54.57% | 0.4038 | 100.00% | 0.00000 |

Among human-decisive unequal-length comparisons, predicted ties remain in the model denominator. The model-own-decisive denominator instead contains all unequal-length comparisons where the model predicts A or B. Longer-response probability is averaged over all unequal-length comparisons.

| Configuration | Human decisive unequal n | Human longer wins | Model longer wins (same subset) | Gap | Model decisive unequal n | Own decisive longer wins | Mean longer probability |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 2752 | 61.08% | 47.82% | -13.26% | 2770 | 63.72% | 36.67% |
| E2 | 2752 | 61.08% | 50.47% | -10.61% | 2642 | 70.14% | 36.72% |
| E3 | 2752 | 61.08% | 47.31% | -13.77% | 2687 | 64.35% | 36.86% |
| E4 | 2752 | 61.08% | 50.55% | -10.54% | 2576 | 71.51% | 36.90% |
| M3 | 2752 | 61.08% | 62.06% | +0.98% | 3094 | 75.02% | 41.20% |
| M3 symmetric | 2752 | 61.08% | 65.23% | +4.14% | 3160 | 76.96% | 41.21% |

## Paired group bootstrap

2,000 replicates seed 271828. The 3621 normalized prompt groups are sampled with replacement, retaining all their paired rows. Percentile 95% intervals quantify evaluation-sample uncertainty, not independent training-seed variation.

| Comparison | Loss difference | 95% CI | TV difference | 95% CI |
|---|---:|---|---:|---|
| E3 minus E1 | -0.003906 | [-0.009615, +0.001399] | -0.012654 | [-0.015402, -0.010017] |
| E2 minus E1 | -0.011598 | [-0.016261, -0.006889] | -0.103768 | [-0.106449, -0.101181] |
| E4 minus E3 | -0.012013 | [-0.016586, -0.007557] | -0.091115 | [-0.093643, -0.088750] |
| E4 minus E1 | -0.015919 | [-0.022057, -0.010157] | -0.103768 | [-0.106449, -0.101181] |
| E4 minus M3 | +0.008085 | [-0.003263, +0.019440] | -0.097331 | [-0.099091, -0.095527] |

Negative differences indicate improvement for loss and TV. A CI containing zero leaves the direction uncertain under this resampling scheme.

## Cost

GPU latency used the same V100 environment, eight comparisons per batch, five warmups and 30 timed iterations with GPU synchronization. Tokenization was excluded; dynamic padding, transfer, softmax and probability averaging were included. M3 is local CPU latency using eight records per batch with text feature extraction included, so timing across model families is descriptive.

| Configuration | Median ms / batch | P95 ms / batch | Examples/s |
|---|---:|---:|---:|
| E1 | 32.28 | 32.39 | 247.40 |
| E2 | 65.04 | 65.43 | 122.75 |
| E3 | 32.36 | 32.67 | 246.61 |
| E4 | 64.97 | 65.21 | 122.93 |
| M3 | 9.69 | 19.71 | 665.40 |
| M3 symmetric | 14.74 | 26.14 | 485.25 |

E3 training allocation/process GPU hours 0.4692; paired inference GPU hours 0.0347.
Total allocated GPU time 1814s (0.5039 GPU-hours), including the initial allocation and continuation. The continuation recorded training and inference timestamps separately.
The one-versus-two-epoch budget comparison used different GPU/software environments. The main E1/E3 comparison matched V100 and software stack and one training seed; uncertainty across seeds and annotation noise remain unresolved. No causal conclusions about verbosity, correctness or fairness follow from these descriptive associations.

Reproduction commands

```text
python -B -m src.paired_inference --config config/augmented_v100.json --checkpoint checkpoint --standard two_epoch_run_v100 --augmented augmented_run --dev development_validation.jsonl.gz --cache cache --output paired_run
.venv/Scripts/python.exe -B -m src.bias_evaluation --dev data/splits/development_validation.jsonl.gz --artifacts models/bias-evaluation --classical models/baseline --output models/bias-evaluation/metrics.json
.venv/Scripts/python.exe -B -m src.report_bias --metrics models/bias-evaluation/metrics.json --standard reports/transformer_two_epoch_metrics.json --augmented models/bias-evaluation/augmented_metrics.json --execution models/bias-evaluation/execution.json --report reports
```
