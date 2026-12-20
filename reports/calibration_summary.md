# Probability calibration

Temperature scaling was fitted only to the 1,724 reserved calibration rows. These are in-sample calibration diagnostics; independent generalization remains unmeasured. All model weights, feature definitions and inference arrangements were preserved.

## Dataset isolation

Calibration rows: 1,724, groups: 1527. Training and development IDs and normalized prompt groups have zero overlap with calibration. All three accessed split checksums match the saved manifests. Prior experiment reports record training/development-only model fitting and selection; calibration entered no previous model fitting. The held-out test file was not opened.

## Method

Positive scalar T optimized in float64 by bounded scalar minimization over log(T) in [-8, 8]. Identity T=1 is explicitly included. Ordinary outputs use logits; symmetric outputs use log probabilities of the already-averaged pair. Zero probabilities are floored at 1e-15 before taking logs; shifted log-sum-exp stabilizes normalization. M0 and M1 retain their original constant probabilities.

| Configuration | T | Before loss | After loss | Before ECE | After ECE | Before Brier | After Brier | Accuracy before/after | Macro F1 before/after |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| M0 | 1.00000 | 1.098612 | 1.098612 | 0.01585 | 0.01585 | 0.66667 | 0.66667 | 34.92% / 34.92% | 0.1725 / 0.1725 |
| M1 | 1.00000 | 1.097240 | 1.097240 | 0.00010 | 0.00010 | 0.66576 | 0.66576 | 34.92% / 34.92% | 0.1725 / 0.1725 |
| M2 | 1.02258 | 1.040662 | 1.040637 | 0.02146 | 0.02089 | 0.62722 | 0.62723 | 45.71% / 45.71% | 0.4468 / 0.4468 |
| M3 | 1.04674 | 1.031485 | 1.031359 | 0.02175 | 0.01134 | 0.62056 | 0.62053 | 46.64% / 46.64% | 0.4583 / 0.4583 |
| M3 symmetric | 0.95181 | 1.026649 | 1.026504 | 0.02930 | 0.02672 | 0.61705 | 0.61688 | 48.03% / 48.03% | 0.4704 / 0.4704 |
| E1 | 1.43661 | 1.062519 | 1.055281 | 0.03968 | 0.01174 | 0.64003 | 0.63623 | 43.74% / 43.74% | 0.4352 / 0.4352 |
| E2 | 1.13576 | 1.042351 | 1.041439 | 0.02664 | 0.03376 | 0.62710 | 0.62676 | 47.22% / 47.22% | 0.4720 / 0.4720 |
| E3 | 1.42080 | 1.058194 | 1.050841 | 0.03976 | 0.01875 | 0.63655 | 0.63271 | 44.90% / 44.90% | 0.4419 / 0.4419 |
| E4 | 1.19121 | 1.041741 | 1.039899 | 0.04322 | 0.03610 | 0.62610 | 0.62539 | 47.85% / 47.85% | 0.4786 / 0.4786 |

| Configuration | Identity NLL | Fitted NLL | Converged | Iterations | Argmax changes |
|---|---:|---:|---|---:|---:|
| M2 | 1.04066232 | 1.04063687 | True | 19 | 0 |
| M3 | 1.03148522 | 1.03135889 | True | 18 | 0 |
| M3 symmetric | 1.02664875 | 1.02650417 | True | 25 | 0 |
| E1 | 1.06251877 | 1.05528092 | True | 27 | 0 |
| E2 | 1.04235060 | 1.04143915 | True | 19 | 0 |
| E3 | 1.05819418 | 1.05084100 | True | 25 | 0 |
| E4 | 1.04174111 | 1.03989864 | True | 26 | 0 |

## Confidence, calibration and order metrics

| Configuration | MCE before/after | Mean confidence before/after | Entropy before/after | Swap consistency before/after | Mean TV before/after |
|---|---|---|---|---|---|
| M0 | 0.01585 / 0.01585 | 0.3333 / 0.3333 | 1.0986 / 1.0986 | 100.00% / 100.00% | 0.000000 / 0.000000 |
| M1 | 0.00010 / 0.00010 | 0.3491 / 0.3491 | 1.0972 / 1.0972 | 0.00% / 0.00% | 0.007178 / 0.007178 |
| M2 | 0.24116 / 0.23898 | 0.4579 / 0.4553 | 1.0384 / 1.0406 | 66.88% / 66.88% | 0.096018 / 0.094094 |
| M3 | 0.16946 / 0.17958 | 0.4733 / 0.4674 | 1.0258 / 1.0314 | 71.17% / 71.17% | 0.095515 / 0.091746 |
| M3 symmetric | 0.18321 / 0.17489 | 0.4665 / 0.4728 | 1.0324 / 1.0265 | 100.00% / 100.00% | 0.000000 / 0.000000 |
| E1 | 0.15040 / 0.09224 | 0.4770 / 0.4353 | 1.0163 / 1.0553 | 59.22% / 59.22% | 0.101997 / 0.073853 |
| E2 | 0.15649 / 0.11612 | 0.4613 / 0.4470 | 1.0273 / 1.0414 | 100.00% / 100.00% | 0.000000 / 0.000000 |
| E3 | 0.18619 / 0.08250 | 0.4849 / 0.4421 | 1.0100 / 1.0508 | 62.12% / 62.12% | 0.089025 / 0.064397 |
| E4 | 0.18619 / 0.09035 | 0.4714 / 0.4507 | 1.0192 / 1.0399 | 100.00% / 100.00% | 0.000000 / 0.000000 |

Before scaling, ordinary E1 and E3 exhibit mean confidence above observed accuracy; temperatures around 1.4 soften these distributions and bring their mean confidence closer to accuracy. E2 has higher ECE after scaling even though its NLL decreases. M2 Brier score increases slightly. The reliability diagrams use marker sizes reflecting bin counts; sparsely populated high-confidence bins can have volatile empirical accuracy.
Reliability diagrams use 15 equal-width confidence bins, with counts and per-bin accuracy/confidence in calibration_metrics.json. ECE decreased for M2, M3, M3 symmetric, E1, E3, E4; ECE increased for E2. Brier improved for M3, M3 symmetric, E1, E2, E3, E4. NLL optimization targets log loss; ECE and Brier behavior is measured separately.
Top-label ECE weights each nonempty bin's absolute confidence-accuracy gap by its fraction of rows. MCE is the largest absolute gap among nonempty bins. Entropy and Brier use the original evaluation definitions.

## Equivariance verification

For a permutation S of class coordinates, log, scalar division, exponentiation and the normalization sum commute with S. Therefore scale(S(p),T) = S(scale(p,T)). Temperature is applied after symmetric averaging with the same T in both orientations. Positive temperature preserves logit ranking; float32 input rounding can produce exact ties, and lowest-index argmax can break oriented hard-class consistency.

| Symmetric configuration | Max TV before | Max TV after | Oriented hard consistency before/after | Exact A/B max ties before/after |
|---|---:|---:|---|---|
| M3 symmetric | 0 | 0 | 100.00% / 100.00% | 0 / 0 |
| E2 | 0 | 0 | 100.00% / 100.00% | 0 / 0 |
| E4 | 0 | 0 | 100.00% / 100.00% | 0 / 0 |

## Cost and reproduction

GPU: Tesla V100-PCIE-32GB, PBS wall 218s (0.0606 GPU-hours), eligible wait 3s, exit 0. Python GPU inference invocation 109.64s. Local scalar-fit/evaluation invocation 1.25s (classical feature inference was cached earlier; its isolated runtime was not recorded). All 49 unit/integration tests passed.
Paired prediction caches are private and tied to model and split checksums. Temperature artifacts include exact checkpoint hashes, feature artifact hashes, inference definitions, class ordering, input kind, fitted temperature, calibration checksum and source hashes.

~~~text
python -B -m src.calibration_gpu --config config/calibration_v1.json --checkpoint checkpoint --standard two_epoch_run_v100 --augmented augmented_run --calibration calibration_validation.jsonl.gz --cache cache --output calibration_run
.venv/Scripts/python.exe -B -m src.fit_calibration --calibration data/splits/calibration_validation.jsonl.gz --config config/calibration_v1.json --artifacts models/calibration --classical models/baseline --baseline reports/baseline_metrics.json --temperatures config/temperatures_v1.json --report reports/calibration_metrics.json
.venv/Scripts/python.exe -B -m src.report_calibration --metrics reports/calibration_metrics.json --execution models/calibration/execution.json --temperatures config/temperatures_v1.json --manifest data/splits/manifest.json --report reports
.venv-transformer/Scripts/python.exe -B -m unittest discover -s tests
~~~

No model was retrained, no configuration was selected or discarded, and no held-out evaluation was executed.
