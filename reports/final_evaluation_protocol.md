# Frozen held-out evaluation protocol

Protocol prepared before held-out access. The test file remains unopened. The reserved manifest declares 5,747 comparisons. The manifest-recorded expected SHA-256 is 2cbd5a14f1b3ad603562d15f59390f72ab0fbda8a75e7a7be0cb02f957d8e639. Verify the actual file checksum only after explicit approval to access it.

## Frozen configurations

| Configuration | Model/inference | Temperature variants |
|---|---|---|
| M0 | Uniform | Unchanged reference |
| M1 | Training class prior | Unchanged reference |
| M2 | TF-IDF logistic regression | Uncalibrated and frozen fitted T |
| M3 | Enhanced logistic regression | Uncalibrated and frozen fitted T |
| M3 symmetric | Enhanced logistic regression, probability averaging | Uncalibrated and frozen fitted T |
| E1 | Standard two-epoch DeBERTa ordinary | Uncalibrated and frozen fitted T |
| E2 | Standard two-epoch DeBERTa symmetric | Uncalibrated and frozen fitted T |
| E3 | Swap-augmented two-epoch DeBERTa ordinary | Uncalibrated and frozen fitted T |
| E4 | Swap-augmented two-epoch DeBERTa symmetric | Uncalibrated and frozen fitted T |

## Evaluation plan

- Primary metric: mean multiclass log loss, fixed A wins/B wins/tie ordering. Report accuracy, macro F1, class precision/recall/F1, confusion matrix and class probabilities.
- Calibration: multiclass Brier score, 15 equal-width top-label ECE, MCE, confidence, entropy and reliability bin counts. Report both variants. Do not fit new temperatures.
- Paired order analysis: same original and swapped input IDs and remapped labels, argmax consistency, TV mean/median/P95/max, directional first-slot effect and per-true-class statistics. Distinguish probability equivariance and hard-argmax ties.
- Verbosity: original word lengths excluding inserted missing/blank turns, signed log length ratio, five frozen bins and human-decisive/unequal denominators previously defined. Report model-own-decisive denominator and longer-response probabilities.
- Paired group bootstrap: 2,000 replicates, seed 271828, canonical JSON of existing normalized prompt groups; resample complete groups with replacement, keep pairing, compute per-example mean NLL and TV differences. Percentile 95% intervals. Negative difference indicates improvement.
- Separate comparisons for both calibrated and uncalibrated variants: E3–E1, E2–E1, E4–E3, E4–E1, E4–M3, E4–E2 and E4–M3 symmetric. Also compare calibrated versus uncalibrated for each applicable model. Preserve every configuration regardless of observed performance.
- Cost: record GPU and CPU software/hardware, batch size eight, five warmups, 30 timed iterations, synchronized GPU, median/P95 latency, throughput, tokenization/feature processing inclusion and scheduler time. Use cached paired predictions and frozen model weights.
- Verify test IDs, groups and manifest assignment isolation from all other splits only after approval. Save row-level predictions privately, aggregate metrics and figures in reports. No further tuning, reranking or selection after test evaluation.

## Frozen hashes

Temperature artifact SHA-256: e9440beb92898c2d1f66f043163334dfa31d0970ef0fda7e71e38e0e2ed6b57c.
Calibration configuration SHA-256: 6608b90c9ce0ddbb5b3581737052ba47549351930f2a3a645495e835f03b8f23.
Calibration dataset SHA-256: 217dc0509f689d5d82818c48bfd658e0ba8aeb0cffd2ddda8cf184f5ea28fe68.

| Configuration | Checkpoint SHA-256 | Fitted T |
|---|---|---:|
| M2 | d319d6ea88b8b52af7aa38e93052587c9150351374e6d81204163e94ed758d14 | 1.02258444317 |
| M3 | 85254847572c842cd760482881506a5bce4b707e984e44fc5cd371eaf308a3b8 | 1.04673890423 |
| M3 symmetric | 85254847572c842cd760482881506a5bce4b707e984e44fc5cd371eaf308a3b8 | 0.951814286857 |
| E1 | 95a46b914278e87e9d1ce479d56fa4328ad91ed6f8b1f151b219e56969b144db | 1.43661142981 |
| E2 | 95a46b914278e87e9d1ce479d56fa4328ad91ed6f8b1f151b219e56969b144db | 1.13575805942 |
| E3 | abb2f33e5945a3588c66d3282fa9fd5199f9b72ad96b315f35a733d1333a7e32 | 1.42080120408 |
| E4 | abb2f33e5945a3588c66d3282fa9fd5199f9b72ad96b315f35a733d1333a7e32 | 1.19121263125 |

Frozen classical feature hashes:

- vectorizer.joblib: 1cc8965b0d2c6426128b3219c332a2897ea1bf7a456419fb74990e5024763dc7
- scaler.joblib: 08bfba47ca0ce967d51d2404063ce517b37790a407c4ad4e72015cf459c052e0
- m2_classifier.joblib: d319d6ea88b8b52af7aa38e93052587c9150351374e6d81204163e94ed758d14
- m3_classifier.joblib: 85254847572c842cd760482881506a5bce4b707e984e44fc5cd371eaf308a3b8

Frozen inference and calibration source hashes:

- features.py: 7c787bf10cd4d5935b57275be25e2bf10aa4f6359b84d17d6477f23e47899a7b
- preprocessing.py: 11983355126bec777070193e300d5dd4f3a8541b02bb439ac60e6ef171acae57
- transformer_data.py: a1d2dcf028a8d02f40055788fd443a3cb5ed32792f81faaef9cca01248abfb90
- augmentation.py: 637902208f419d80f0a83c909f981a164cb580430a943def13a97e841f74b80c
- symmetric_inference.py: 8e652ae802a325464d9de41a8482141a104a18370e1af42022960f4bc54a7c87
- calibration.py: 54155f49fa04f870b4b148fc4a34a2b259a6995fe5ce6d1c1c204cb7fbd2ed8d
- calibration_gpu.py: 3e750226070db7f66905e873eb4f887e71d9eee966d21578f50eec50027dd0c8
- final_evaluation.py: 440561b71b06a98de776d831db77039cf393e2796acff35106298b25b077d3e6
- paired_inference.py: 39e82248ae14a0a2f8bb6445910e5b00598e7e0f85c0896614b4655bea398bc7
- fit_calibration.py: 5bf312163e50ea24bd012335ed7b00a54cf452cf46eff4ae2b9283e30762a71e
- calibration_data.py: 88c5ff1343f6398583ec4e71e94ccdc8491e7566e9eb25895e00fcac115588db
- bias_evaluation.py: a3d43a9b773dbfa58a33b44d682f4c724712482d0226f89775ab257964819e61
- paired_bootstrap.py: d04a2416703f91daeab9ce61efe3cd995d0ce2b0145f64a92b5777b9dcd5e809

M0/M1 reference baseline report SHA-256: 8e938e0a8282cbdd0d1600089c11a25966f4bb20ce0d2e9f53677693df26cecf.
The pure array evaluation engine src/final_evaluation.py was tested only with synthetic fixtures. It applies frozen temperature parameters and fixed comparisons. Actual test prediction generation and evaluation require explicit approval. No held-out metrics are available.
