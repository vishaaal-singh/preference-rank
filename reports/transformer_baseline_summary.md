# Standard transformer baseline

**Completed one standard epoch on PADUM.**

- GPU: NVIDIA A100 80GB PCIe; FP16; 512 tokens; microbatch 8, accumulation 2.
- Examples: 45,977; nonpadding tokens: 18,034,698; successful updates: 2,874; skipped: 0.
- Training loss: 1.086437; training/evaluation interval: 342.8 seconds; examples/s: 134.14.
- Invocation wall time: 545.5s; peak allocated/reserved: 4.900/5.297 GiB.
- Final checkpoint: 541.31 MiB. Saved and reloaded state checksum matched.
- Initial state checksum: b7b55744571ac31fc308bc671bcd9e36bb417b82bc2fc90cd21c2e2f3e72a68d.

## Development comparison

| Model | Log loss | Accuracy | Macro F1 |
|---|---:|---:|---:|
| M0 | 1.098612 | 34.93% | 0.1726 |
| M1 | 1.097201 | 34.93% | 0.1726 |
| M2 | 1.048005 | 45.28% | 0.4438 |
| M3 | 1.041027 | 46.69% | 0.4582 |
| DeBERTa | 1.081580 | 38.56% | 0.3843 |

Final transformer log-loss reduction relative to M3 is -0.040553 (-3.90%); accuracy change -8.13 percentage points; macro F1 change -0.0738.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| A wins | 0.3592 | 0.4448 | 0.3975 |
| B wins | 0.4065 | 0.3098 | 0.3516 |
| Tie | 0.4052 | 0.4026 | 0.4039 |

Confusion matrix (observed rows, predicted columns): [[625, 392, 388], [603, 426, 346], [512, 230, 500]]
Predicted counts (A/B/tie): [1740, 1048, 1234]

## Development checkpoints

| Attempted step | Log loss | Accuracy | Macro F1 |
|---:|---:|---:|---:|
| 719 | 1.089729 | 36.75% | 0.3275 |
| 1437 | 1.090975 | 36.90% | 0.2922 |
| 2156 | 1.083072 | 37.39% | 0.3237 |
| 2874 | 1.081580 | 38.56% | 0.3843 |

## Reproducibility

Initial weights and final weights are saved separately. The fixed sampler order and configuration, exact artifact hashes, software versions, optimizer/update history and full development metrics are in the aggregate JSON. Per-example predictions and checkpoints are private. The primary checkpoint is the final one-epoch state. Biases and one-dimensional parameters receive zero weight decay. Warmup is 287 updates; linear decay and scheduler advancement occur only on successful updates.

[Training curves](figures/transformer_baseline/training_curves.png) · [Development curves](figures/transformer_baseline/development_curves.png) · [Confusion matrix](figures/transformer_baseline/confusion.png)

## Execution and interpretation

PBS admitted the approved A100 configuration through the dedicated production queue. Eligible wait was 11 seconds, and the job completed in 12 minutes 2 seconds with exit code 0. The smoke test passed before full training. All 31 local unit tests passed. Independent local sklearn evaluation of the 4,022 private development prediction rows matched the aggregate metrics after renormalizing FP32 softmax rounding deviations (maximum 1.04e-7). The remote initial, resume and final checkpoint and development prediction hashes were independently checked, and the retrieved prediction/metrics files matched the remote hashes. The final model was reloaded and its state checksum matched.

The final development loss of 1.081580 exceeds the enhanced logistic regression result of 1.041027 by 0.040553 (3.90%). Accuracy and macro F1 also declined. Development loss improved between the halfway checkpoint and the end, but it is still worse than M3. This is an observed one-epoch result, and it does not establish whether additional epochs, changed optimization or mechanisms for preference bias would help. The class distribution shifted markedly across checkpoints, including zero predicted B wins at 50%; the final checkpoint predicts all three classes. Training and development curves motivate further diagnostics before the next approved experiment.

The private checkpoints are located under PADUM scratch/preference_rank_day3/standard_run: initial.safetensors, resume.pt and final/model.safetensors. The per-example development predictions are archived locally under models/transformer-standard and ignored by Git. Calibration and held-out test remain reserved. The next experiment requires user approval.
