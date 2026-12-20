# Controlled transformer training-budget comparison

Completed using the approved V100 fallback. Both budgets start from the same saved initial checkpoint and use the same training and development data. The first epoch permutation is identical. The two-epoch experiment uses a second deterministic permutation and a complete 575-update warmup and linear decay schedule.

| Model or budget | Development log loss | Accuracy | Macro F1 |
|---|---:|---:|---:|
| M3 enhanced LR | 1.041027 | 46.69% | 0.4582 |
| One epoch, A100 | 1.081580 | 38.56% | 0.3843 |
| Two epochs, V100 | 1.065031 | 43.19% | 0.4289 |

Measured log-loss improvement 0.016549. Predefined target 1.076580. Selected budget: 2 epoch(s).
The budget comparison also changes the GPU and software stack due to scheduler availability. It cannot isolate the causal effect of epoch count or hardware. The one-epoch checkpoint remains available. The selected budget must be used consistently for the eventual standard and response-swap augmented pair, with comparable hardware wherever possible.

## Learning trajectory

| Updates | Development loss | Accuracy | Macro F1 | Predicted A/B/tie |
|---:|---:|---:|---:|---|
| 719 | 1.090827 | 36.28% | 0.2931 | [2492, 31, 1499] |
| 1437 | 1.094533 | 37.15% | 0.2940 | [2594, 0, 1428] |
| 2156 | 1.085737 | 37.22% | 0.2903 | [48, 3100, 874] |
| 2874 | 1.088839 | 38.94% | 0.3779 | [757, 1715, 1550] |
| 3593 | 1.083467 | 39.41% | 0.3399 | [2893, 242, 887] |
| 4311 | 1.078305 | 41.92% | 0.4101 | [2026, 1130, 866] |
| 5030 | 1.079286 | 43.01% | 0.4241 | [1895, 903, 1224] |
| 5748 | 1.065031 | 43.19% | 0.4289 | [1713, 1076, 1233] |

## Execution and reproducibility

- Examples 91,954; successful updates 5,748; skipped updates 0; nonpadding tokens 36,069,396.
- Mean training loss 1.069744; training/evaluation interval throughput 66.40 examples/s.
- GPU Tesla V100-PCIE-32GB; peak allocated/reserved memory 4.915/5.523 GiB.
- PBS total allocated wall time 1596 seconds (0.4433 GPU-hours).
- Final confusion matrix: [[726, 286, 393], [524, 511, 340], [463, 279, 500]].
- Verified the final checkpoint reload state and independently recomputed all three development metrics using the 4,022 prediction rows and matching IDs/labels.
- Actual software versions, deterministic order hashes, checkpoint checksums and scheduler details are in the aggregate JSON. Raw records, predictions and checkpoints remain private.

No calibration, test evaluation, augmented model training or deployment was performed.
