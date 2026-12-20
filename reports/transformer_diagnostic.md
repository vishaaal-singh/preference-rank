# Transformer underperformance diagnostic

## 1. Verified findings

Only the existing training and development splits were used. The original configuration, checkpoints and baseline results were preserved.

| Model | Log loss | Accuracy | Macro F1 |
|---|---:|---:|---:|
| DeBERTa | 1.081580 | 38.56% | 0.3843 |
| M3 | 1.041027 | 46.69% | 0.4582 |

## 2. Implementation audit

- Training uses integer A/B/tie labels 0/1/2 and Hugging Face three-class cross-entropy on logits. The context pooler uses the first token ([CLS]), followed by dropout and classification.
- Each microbatch mean loss is weighted by its example count divided by the actual effective batch size. Gradients are cleared once at the start of an effective batch. The final partial update uses its own denominator. Existing CPU tests verify partial accumulation and checkpoint restore.
- FP16 autocast precedes scaled backward. Unscaling occurs before global norm clipping at 1.0, then the optimizer and scaler update, followed by scheduler advancement on successful updates. Logging detaches only the scalar loss. All 2,874 updates succeeded.
- AdamW groups biases and one-dimensional tensors without weight decay; other tensors use 0.01. Initial LR warmup spans 287 updates, then decays linearly to zero.
- Both splits use identical balanced formatting, role headers and special-token construction. Padding masks exclude dynamic padding. Only input IDs, masks and integer labels enter the model. Audit IDs associate predictions with labels outside the model. All 4,022 saved development IDs and labels matched in order.
- Previous verification established that the initial checkpoint was saved before training, its smoke-run reinitialization hash matched, the final checkpoint reloaded exactly, and artifact checksums matched. Five deterministic examples were inspected structurally, with counts recorded in the aggregate JSON.

- Exact equality verified for 102 pretrained encoder tensors. Regenerated initial state SHA-256 matched b7b55744571ac31fc308bc671bcd9e36bb417b82bc2fc90cd21c2e2f3e72a68d.
- All 141,897,219 trainable parameters are included exactly once across 106 optimizer tensors. Tokenizer size 128,001; embedding rows 128,100.
- Loading diagnostics show newly initialized classification and pooler tensors. Unused pretraining heads account for unexpected keys. No mismatched shapes or loading errors.

| Parameter | Relative change | Absolute delta norm |
|---|---:|---:|
| classifier.bias | 8.77034e+07 | 8.77034e-05 |
| classifier.weight | 0.0270683 | 0.0260429 |
| deberta.embeddings.word_embeddings.weight | 0.00697372 | 4.45283 |
| deberta.encoder.layer.0.attention.self.query_proj.weight | 0.0135213 | 0.693091 |
| deberta.encoder.layer.2.attention.self.query_proj.weight | 0.0160183 | 0.692383 |
| deberta.encoder.layer.5.attention.self.query_proj.weight | 0.0163704 | 0.701989 |
| pooler.dense.bias | 1.11519e+10 | 0.0111519 |
| pooler.dense.weight | 0.0343701 | 0.528627 |

Relative change is the L2 norm of final minus initial divided by max(initial norm, 1e-12). Zero-initialized biases require interpreting absolute change alongside the ratio.

## 3. Learning curves and gradient flow

Quarter-weighted training losses: 1.095822, 1.087774, 1.084056, 1.078078.
Pre-clip gradient norms ranged from 0.217 to 7.830, median 2.603. Clipping applied on 97.49% of updates; zero gradients 0.
Development log loss temporarily rose at halfway, then improved. Zero B-win predictions at halfway recovered by the final checkpoint. This is temporary prediction concentration. Conventional overfitting is not established because the final development loss improved alongside training loss.

| Update | Log loss | Accuracy | Macro F1 | Predicted A/B/tie |
|---:|---:|---:|---:|---|
| 719 | 1.089729 | 36.75% | 0.3275 | [2356, 287, 1379] |
| 1437 | 1.090975 | 36.90% | 0.2922 | [2575, 0, 1447] |
| 2156 | 1.083072 | 37.39% | 0.3237 | [273, 2603, 1146] |
| 2874 | 1.081580 | 38.56% | 0.3843 | [1740, 1048, 1234] |

## 4. Development error analysis

Mean predicted probabilities A/B/tie: 0.3405, 0.3291, 0.3304. Median confidence 0.3743; median entropy 1.0879 nats (uniform entropy 1.098612).
Per-example loss median 1.0443, 95th percentile 1.4627, maximum 2.5671. The ten highest-loss examples are summarized in aggregate in the JSON; individual structures remain private.
Confusion matrix: [[625, 392, 388], [603, 426, 346], [512, 230, 500]].

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| A wins | 0.3592 | 0.4448 | 0.3975 |
| B wins | 0.4065 | 0.3098 | 0.3516 |
| Tie | 0.4052 | 0.4026 | 0.4039 |

Combined response retention is the sum of retained response A and B content tokens divided by the sum of original response A and B tokens. Cut markers and role headers are excluded. A zero denominator maps to one. Length-gap ratio is absolute token count difference divided by total response tokens.

| Group | n | DeBERTa loss | M3 loss | Loss gap | DeBERTa acc | M3 acc | DeBERTa F1 | M3 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no truncation | 1907 | 1.0753 | 1.0288 | +0.0465 | 39.64% | 47.46% | 0.3859 | 0.4737 |
| truncated | 2115 | 1.0873 | 1.0521 | +0.0352 | 37.59% | 46.00% | 0.3672 | 0.4327 |
| retention 100% | 1956 | 1.0757 | 1.0292 | +0.0465 | 39.57% | 47.44% | 0.3852 | 0.4736 |
| retention 75–<100% | 526 | 1.0957 | 1.0664 | +0.0293 | 36.88% | 45.63% | 0.3556 | 0.4310 |
| retention 50–<75% | 807 | 1.0893 | 1.0476 | +0.0418 | 35.69% | 45.48% | 0.3405 | 0.4068 |
| retention <50% | 733 | 1.0786 | 1.0471 | +0.0314 | 40.25% | 46.79% | 0.3893 | 0.4526 |
| single turn | 3502 | 1.0812 | 1.0408 | +0.0404 | 39.03% | 46.66% | 0.3902 | 0.4587 |
| multi turn | 520 | 1.0841 | 1.0425 | +0.0416 | 35.38% | 46.92% | 0.3323 | 0.4500 |
| actual A | 1405 | 1.0744 | 0.9768 | +0.0976 | 44.48% | 56.23% | — | — |
| actual B | 1375 | 1.0964 | 1.0126 | +0.0838 | 30.98% | 49.89% | — | — |
| actual tie | 1242 | 1.0733 | 1.1452 | -0.0719 | 40.26% | 32.37% | — | — |
| A longer | 1956 | 1.0841 | 1.0398 | +0.0443 | 38.29% | 47.44% | 0.3675 | 0.4216 |
| B longer | 2022 | 1.0809 | 1.0442 | +0.0367 | 38.53% | 45.70% | 0.3858 | 0.4239 |
| equal token length | 44 | 1.0009 | 0.9527 | +0.0482 | 52.27% | 59.09% | 0.3989 | 0.4732 |
| similar lengths (relative gap <=0.1) | 1009 | 1.0857 | 1.0728 | +0.0128 | 36.37% | 42.91% | 0.3614 | 0.4272 |
| moderate length gap (0.1–0.5) | 2176 | 1.0853 | 1.0509 | +0.0344 | 37.68% | 45.13% | 0.3764 | 0.4416 |
| strong length gap (>=0.5) | 837 | 1.0669 | 0.9770 | +0.0899 | 43.49% | 55.32% | 0.4319 | 0.5306 |

M3 leads both truncated and untruncated groups. Its advantage is greatest among strongly unequal-length responses, consistent with a possible benefit from explicit numerical comparison features. DeBERTa performs better on actual ties by log loss. These subgroup associations do not establish causality. A/B prediction frequencies alone cannot establish response-order sensitivity.

## 5. Small-subset learning diagnostic

Sample: {'0': 43, '1': 43, '2': 42}; seed 42. Ten-update linear warmup followed by constant 2e-5. Evaluated in evaluation mode on the same training examples. Successful updates 100, skipped 0. Peak allocated/reserved memory 4.907/5.469 GiB.

| Update | Loss | Accuracy | Macro F1 |
|---:|---:|---:|---:|
| 0 | 1.110421 | 32.81% | 0.1647 |
| 25 | 1.086148 | 51.56% | 0.4856 |
| 50 | 0.893564 | 57.03% | 0.5423 |
| 100 | 0.060600 | 98.44% | 0.9843 |

Median pre-clip gradient norm 3.3860; clipping fraction 98.00%.
Python invocation wall time 129.94s; learning and diagnostic save interval 32.98s.
Separate diagnostic checkpoint SHA-256: f0a1641eba0d374e4eb385edddb22507e12d373d94a9738e597075d04a8d9a10.

This diagnostic measures memorization of a small training subset.

| Diagnostic parameter | Relative change | Absolute delta norm |
|---|---:|---:|
| classifier.bias | 4.20453e+08 | 0.000420453 |
| classifier.weight | 0.0207206 | 0.0199358 |
| deberta.encoder.layer.0.attention.self.query_proj.weight | 0.0065072 | 0.333554 |
| deberta.encoder.layer.1.attention.self.query_proj.weight | 0.00729128 | 0.326788 |
| deberta.encoder.layer.2.attention.self.query_proj.weight | 0.00752332 | 0.325191 |
| deberta.encoder.layer.3.attention.self.query_proj.weight | 0.00730671 | 0.320163 |
| deberta.encoder.layer.4.attention.self.query_proj.weight | 0.00818253 | 0.35551 |
| deberta.encoder.layer.5.attention.self.query_proj.weight | 0.0113586 | 0.487076 |
| pooler.dense.bias | 9.38361e+09 | 0.00938361 |
| pooler.dense.weight | 0.0410918 | 0.632009 |

Actual GPU: Tesla V100-PCIE-32GB. FP16 with gradient scaling. The V100 fallback used the previously verified saved original initialization. The loaded state hash matched the original and the fresh initialization also reproduced it.
The diagnostic used a different GPU and software stack from the standard A100 experiment. This limits direct throughput comparisons; the memorization result confirms the learning path works under the fallback setup.

## 6. Interpretation and next experiment

Verified: the one-epoch model improves slowly with nonzero gradients, frequent clipping, diffuse predictions, and a transient B-class collapse. M3 remains stronger on development.
Plausible explanations include insufficient optimization over the one-epoch budget, differences in explicit length/similarity features, information lost by truncation, and difficult or noisy human preferences. No learning-rate sweep was performed. Neither underfitting nor overfitting is conclusively established. The zero-skipped-update record rules out skipped FP16 steps as an explanation.

The practical memorization target was achieved. A controlled two-epoch standard experiment is justified for consideration, subject to approval. Restart from the original initial weights with 5,748 update opportunities, approximately 575 warmup updates and linear decay across both epochs. Select two epochs only if final development log loss is at most 1.076580. Both budgets must restart from the same initial weights and use their respective complete warmup/decay schedules. Preserve the one-epoch budget if improvement is below 0.005 or development loss worsens. Investigate numerical instability before proceeding. This compares training budgets and associated schedules. The eventual standard/augmented pair must share identical exposure ordering, initialization, budget, optimizer schedule, effective batch size, sequence length, precision and preferably hardware.

## 7. Reproduction and limitations

Commands from project root:

~~~text
.venv/Scripts/python.exe -B -m src.analyze_transformer_diagnostic classical
.venv-transformer/Scripts/python.exe -B -m src.analyze_transformer_diagnostic development
.venv-transformer/Scripts/python.exe -B -m unittest discover -s tests -v
python -B -m src.transformer_diagnostic --config config/diagnostic.json --standard-config config/standard_a100.json --checkpoint checkpoint --initial standard_run/initial.safetensors --final standard_run/final/model.safetensors --train train.jsonl.gz --cache cache --output diagnostic_audit --audit-only
python -B -m src.transformer_diagnostic --config config/diagnostic_v100.json --standard-config config/standard_a100.json --checkpoint checkpoint --initial standard_run/initial.safetensors --final standard_run/final/model.safetensors --train train.jsonl.gz --cache cache --output diagnostic_run_v100 --verified-audit diagnostic_audit/audit.json
python -B -m src.report_transformer_diagnostic
~~~

The aggregate JSON records checksums and measures. Original software versions and sampler details remain in transformer_baseline_metrics.json. Diagnostic execution status and test results are recorded below.

~~~json
{
  "v100_wall_seconds": 163,
  "tests_passed": 33,
  "a100_queue_wait_seconds_lower_bound": 1906,
  "exit_status": 0,
  "initial_audit": "passed",
  "actual_cpu_cores": 1,
  "a100_status": "cancelled while queued with user approval",
  "v100_gpu_hours": 0.04527777777777778,
  "v100_queue_wait_seconds": 245,
  "metrics_sha256": "4ae31c987ddbf1d53877fdae6e4f68a1b9684f023952ad11fc48edaba1f704a7",
  "status": "completed",
  "checkpoint_hash_verified": true
}
~~~

No calibration, held-out test evaluation, augmented training or full two-epoch experiment occurred. The small subset, when measured, cannot establish generalization. Subgroup sizes differ and comparisons are descriptive.

[Diagnostic plots](figures/transformer_diagnostic/)
