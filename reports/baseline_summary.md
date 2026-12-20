# PreferenceRank | Day 2 Phase 3 classical baseline

## Environment and protocol

Local Windows x64 CPU run on an 11th Gen Intel Core i5-1135G7, with eight logical CPUs and 15.73 GiB RAM. Software and limits: platform Windows-10-10.0.26300-SP0, python 3.11.9, numpy 2.4.6, scipy 1.17.1, sklearn 1.8.0, matplotlib 3.11.2, joblib 1.6.0, zlib 1.3.1, blas_thread_limit 4.

- **Fit:** 45,977 original training rows.
- **Development:** 4,022 rows, 3,621 groups, and class counts [1405, 1375, 1242].
- **Calibration reserve:** 1,724 rows and 1,527 groups.
- **Test reserve:** 5,747 rows from the Phase 2 manifest.

The original splits were preserved. A shuffled 10-fold StratifiedGroupKFold with seed 42 assigned validation folds 0?6 to development and 7?9 to calibration. Read-back matched every parent validation record byte for byte and verified output checksums, manifest assignments, and zero overlap in source IDs, normalized prompt groups, and order-independent fingerprints. Calibration and test did not enter fitting, hyperparameter selection, or model comparison.

## Models and inputs

- M0 assigns 1/3 to every outcome. Exact argmax ties go to the lowest class ID (A wins for M0). Log loss averages the negative natural logarithm of the probability assigned to the observed class. Measured uniform log loss equaled ln(3) within 1e-12.
- M1 predicts the training priors: 0.349088, 0.341910, 0.309002, in A/B/tie order.
- M2 uses a shared TF-IDF vocabulary and IDF fitted on the training prompt, A, and B documents. The sparse columns are [Vp, Va, Vb, Va ? Vb]. The signed difference gives a direct contrast for each vocabulary term. It is a linear combination of the A and B blocks, so it changes the regularized parameterization without adding independent text information. The Logistic Regression softmax converts class scores to probabilities, and L2 penalizes large coefficients. Each run used L-BFGS, max_iter=500, and the listed C values. Smaller C means stronger regularization.
- M3 adds eight standardized features: log1p A and B word lengths, log((A+1)/(B+1)), prompt?A and prompt?B cosine similarities, their difference, A?B cosine similarity, and turn count. Audit indices identify placeholder positions solely to recover the actual word counts, including preserving literal marker strings when those originated in the response. They are not feature columns. A zero TF-IDF vector produces cosine 0 by convention. The scaler saw training rows only.

The vocabulary has 20,000 features. TF-IDF uses unigrams and bigrams, max_features=20,000, min_df=3, sublinear term frequency (1 + log(tf)), case preservation, and row L2 normalization. The default word token pattern takes Unicode word tokens of at least two characters, skips most punctuation, and drops single-character tokens such as many code variables. Turns are kept in order with an explicit separator token, so any bigram touching a turn boundary contains the separator. This representation can miss character-level cues, programming syntax, and meaning beyond adjacent tokens. Only prompt/A/B text and derived measurements enter the predictor. IDs and model metadata stay outside the feature matrices.

| Model | Dataset | Matrix dimensions | Nonzero entries | Density | CSR storage |
|---|---|---:|---:|---:|---:|
| M2 | train | 45,977 ? 80,000 | 25,052,935 | 0.681% | 286.9 MiB |
| M2 | development | 4,022 ? 80,000 | 2,216,367 | 0.689% | 25.4 MiB |
| M3 | train | 45,977 ? 80,008 | 25,420,751 | 0.691% | 291.1 MiB |
| M3 | development | 4,022 ? 80,008 | 2,248,543 | 0.699% | 25.7 MiB |

CSR storage counts the value, index, and row-pointer buffers. Only the eight-column numerical block was dense before conversion to CSR. The process peak working set sampled during the run reached about 2.05 GiB. All runs completed without a memory allocation error.

## Hyperparameter search

Shared vectorizer fit took 48.35 s. M3 numerical scaler fit, including computing the training numerical block, took 0.15 s. Candidate fit times below exclude feature extraction and validation scoring.

| Model | C | Development log loss | Fit seconds | Iterations | Warnings |
|---|---:|---:|---:|---:|---|
| M2 | 0.1 | 1.048005 | 7.06 | 35 | None |
| M2 | 1 | 1.173721 | 20.37 | 118 | None |
| M2 | 10 | 1.828416 | 35.28 | 199 | None |
| M3 | 0.1 | 1.041027 | 17.31 | 104 | None |
| M3 | 1 | 1.166185 | 52.33 | 311 | None |
| M3 | 10 | 1.813659 | 76.42 | 464 | None |

## Development performance

| Model | Selected C | Log loss | Accuracy | Macro F1 | Median ms / 128 rows | P95 ms / 128 rows |
|---|---:|---:|---:|---:|---:|---:|
| M0 | ? | 1.098612 | 0.3493 | 0.1726 | 0.003 | 0.005 |
| M1 | ? | 1.097201 | 0.3493 | 0.1726 | 0.003 | 0.004 |
| M2 | 0.1 | 1.048005 | 0.4528 | 0.4438 | 71.313 | 118.431 |
| M3 | 0.1 | 1.041027 | 0.4669 | 0.4582 | 73.854 | 93.568 |

Latency uses one warm-up and 30 timed calls on the same first 128 development rows in source order. It includes TF-IDF transformation, matrix assembly, and probability prediction for M2/M3, plus numeric feature construction and scaling for M3. JSON reading, document extraction, and word counting are outside the timed section. M0/M1 time only probability-batch construction. Models ran with a four-thread BLAS limit. The selected saved classifiers were reloaded with the saved vectorizer and scaler where applicable, and their probabilities matched for the first 128 rows.

### M0

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| A wins | 0.3493 | 1.0000 | 0.5178 | 1,405 |
| B wins | 0.0000 | 0.0000 | 0.0000 | 1,375 |
| Tie | 0.0000 | 0.0000 | 0.0000 | 1,242 |

Confusion matrix rows are observed classes and columns are predicted classes in A/B/tie order.

| Observed | A wins | B wins | Tie |
|---|---:|---:|---:|
| A wins | 1,405 | 0 | 0 |
| B wins | 1,375 | 0 | 0 |
| Tie | 1,242 | 0 | 0 |

[M0 confusion matrix](figures/baseline/m0_confusion.png)

### M1

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| A wins | 0.3493 | 1.0000 | 0.5178 | 1,405 |
| B wins | 0.0000 | 0.0000 | 0.0000 | 1,375 |
| Tie | 0.0000 | 0.0000 | 0.0000 | 1,242 |

Confusion matrix rows are observed classes and columns are predicted classes in A/B/tie order.

| Observed | A wins | B wins | Tie |
|---|---:|---:|---:|
| A wins | 1,405 | 0 | 0 |
| B wins | 1,375 | 0 | 0 |
| Tie | 1,242 | 0 | 0 |

[M1 confusion matrix](figures/baseline/m1_confusion.png)

### M2

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| A wins | 0.4614 | 0.5537 | 0.5034 | 1,405 |
| B wins | 0.4537 | 0.4771 | 0.4651 | 1,375 |
| Tie | 0.4348 | 0.3116 | 0.3630 | 1,242 |

Confusion matrix rows are observed classes and columns are predicted classes in A/B/tie order.

| Observed | A wins | B wins | Tie |
|---|---:|---:|---:|
| A wins | 778 | 379 | 248 |
| B wins | 464 | 656 | 255 |
| Tie | 444 | 411 | 387 |

[M2 confusion matrix](figures/baseline/m2_confusion.png)

### M3

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| A wins | 0.4742 | 0.5623 | 0.5145 | 1,405 |
| B wins | 0.4721 | 0.4989 | 0.4851 | 1,375 |
| Tie | 0.4452 | 0.3237 | 0.3748 | 1,242 |

Confusion matrix rows are observed classes and columns are predicted classes in A/B/tie order.

| Observed | A wins | B wins | Tie |
|---|---:|---:|---:|
| A wins | 790 | 359 | 256 |
| B wins | 444 | 686 | 245 |
| Tie | 432 | 408 | 402 |

[M3 confusion matrix](figures/baseline/m3_confusion.png)

## Interpretation and limitations

**M3** had the lowest development log loss (1.041027); its difference from M1 was 0.056174. M3 log loss was 0.006978 lower than M2 on the same 4,022 rows. The comparison measures the effect of adding the entire numerical block in this experiment. It does not isolate individual features or establish a causal effect of response length. Development scores were used to choose C, so they are selection results. Calibration and final test evaluation are reserved for later phases. Exact grouping cannot rule out paraphrases or shared templates across splits.

## Reproduction

From the repository root with the existing environment and Phase 2 splits:

~~~powershell
.\.venv\Scripts\python.exe -B -m src.train_baseline
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
~~~

All 20 tests passed. No response swaps, calibration, test evaluation, or transformer training were performed.

[Machine-readable metrics](baseline_metrics.json) ? [Model comparison plot](figures/baseline/model_comparison.png)
