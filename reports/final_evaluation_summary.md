# Frozen held-out evaluation

The approved protocol was executed once on all 5,747 reserved test comparisons. All nine configurations and 16 variants are retained. No model, temperature, preprocessing or threshold was fitted or changed after test access.

## Integrity and execution

Test rows 5,747; normalized prompt groups 5,101; class counts [2006, 1965, 1776]. All frozen hashes matched, including both transformer checkpoints, classical feature artifacts, temperature artifact, configuration and evaluation sources. ID, group and swap-invariant fingerprint overlaps with training, development and calibration were all zero. All 49 existing tests passed.

Test dataset SHA-256: 2cbd5a14f1b3ad603562d15f59390f72ab0fbda8a75e7a7be0cb02f957d8e639.
Temperature artifact SHA-256: e9440beb92898c2d1f66f043163334dfa31d0970ef0fda7e71e38e0e2ed6b57c.

## Predictive performance and calibration

| Configuration | Variant | Log loss | Accuracy | Macro F1 | Brier | ECE | MCE | Confidence | Entropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | uncalibrated | 1.098612 | 34.91% | 0.1725 | 0.666667 | 0.015718 | 0.015718 | 0.3333 | 1.0986 |
| M1 | uncalibrated | 1.097230 | 34.91% | 0.1725 | 0.665755 | 0.000036 | 0.000036 | 0.3491 | 1.0972 |
| M2 | uncalibrated | 1.041430 | 45.45% | 0.4442 | 0.627085 | 0.017171 | 0.121177 | 0.4595 | 1.0377 |
| M2 | calibrated | 1.041373 | 45.45% | 0.4442 | 0.627092 | 0.016134 | 0.120524 | 0.4568 | 1.0400 |
| M3 | uncalibrated | 1.036930 | 47.17% | 0.4634 | 0.622828 | 0.006999 | 0.113582 | 0.4743 | 1.0253 |
| M3 | calibrated | 1.036540 | 47.17% | 0.4634 | 0.622741 | 0.008958 | 0.109878 | 0.4683 | 1.0310 |
| M3 symmetric | uncalibrated | 1.028107 | 48.03% | 0.4711 | 0.617153 | 0.016475 | 0.144355 | 0.4661 | 1.0328 |
| M3 symmetric | calibrated | 1.028018 | 48.03% | 0.4711 | 0.616950 | 0.010850 | 0.083325 | 0.4725 | 1.0269 |
| E1 | uncalibrated | 1.055682 | 44.42% | 0.4409 | 0.636658 | 0.039533 | 0.152495 | 0.4755 | 1.0179 |
| E1 | calibrated | 1.050921 | 44.42% | 0.4409 | 0.633844 | 0.012821 | 0.171248 | 0.4341 | 1.0563 |
| E2 | uncalibrated | 1.042822 | 45.88% | 0.4585 | 0.628144 | 0.019373 | 0.101446 | 0.4576 | 1.0296 |
| E2 | calibrated | 1.042110 | 45.88% | 0.4585 | 0.627766 | 0.022575 | 0.121557 | 0.4437 | 1.0434 |
| E3 | uncalibrated | 1.049797 | 44.74% | 0.4398 | 0.633005 | 0.037607 | 0.142495 | 0.4849 | 1.0093 |
| E3 | calibrated | 1.044758 | 44.74% | 0.4398 | 0.629755 | 0.007018 | 0.100398 | 0.4423 | 1.0503 |
| E4 | uncalibrated | 1.040812 | 46.39% | 0.4636 | 0.626709 | 0.024350 | 0.104992 | 0.4687 | 1.0191 |
| E4 | calibrated | 1.039095 | 46.39% | 0.4636 | 0.625757 | 0.027660 | 0.058627 | 0.4485 | 1.0397 |

## Class-level results

| Variant | Class | Precision | Recall | F1 | Support | Mean probability | Predicted count |
|---|---|---:|---:|---:|---:|---:|---:|
| M0 uncalibrated | A wins | 0.3491 | 1.0000 | 0.5175 | 2006 | 0.3333 | 5747 |
| M0 uncalibrated | B wins | 0.0000 | 0.0000 | 0.0000 | 1965 | 0.3333 | 0 |
| M0 uncalibrated | Tie | 0.0000 | 0.0000 | 0.0000 | 1776 | 0.3333 | 0 |
| M1 uncalibrated | A wins | 0.3491 | 1.0000 | 0.5175 | 2006 | 0.3491 | 5747 |
| M1 uncalibrated | B wins | 0.0000 | 0.0000 | 0.0000 | 1965 | 0.3419 | 0 |
| M1 uncalibrated | Tie | 0.0000 | 0.0000 | 0.0000 | 1776 | 0.3090 | 0 |
| M2 uncalibrated | A wins | 0.4733 | 0.5444 | 0.5064 | 2006 | 0.3492 | 2307 |
| M2 uncalibrated | B wins | 0.4497 | 0.5053 | 0.4759 | 1965 | 0.3423 | 2208 |
| M2 uncalibrated | Tie | 0.4278 | 0.2967 | 0.3504 | 1776 | 0.3085 | 1232 |
| M2 calibrated | A wins | 0.4733 | 0.5444 | 0.5064 | 2006 | 0.3488 | 2307 |
| M2 calibrated | B wins | 0.4497 | 0.5053 | 0.4759 | 1965 | 0.3421 | 2208 |
| M2 calibrated | Tie | 0.4278 | 0.2967 | 0.3504 | 1776 | 0.3091 | 1232 |
| M3 uncalibrated | A wins | 0.4892 | 0.5518 | 0.5186 | 2006 | 0.3488 | 2263 |
| M3 uncalibrated | B wins | 0.4696 | 0.5186 | 0.4929 | 1965 | 0.3427 | 2170 |
| M3 uncalibrated | Tie | 0.4452 | 0.3294 | 0.3786 | 1776 | 0.3085 | 1314 |
| M3 calibrated | A wins | 0.4892 | 0.5518 | 0.5186 | 2006 | 0.3481 | 2263 |
| M3 calibrated | B wins | 0.4696 | 0.5186 | 0.4929 | 1965 | 0.3422 | 2170 |
| M3 calibrated | Tie | 0.4452 | 0.3294 | 0.3786 | 1776 | 0.3097 | 1314 |
| M3 symmetric uncalibrated | A wins | 0.5004 | 0.5568 | 0.5271 | 2006 | 0.3449 | 2232 |
| M3 symmetric uncalibrated | B wins | 0.4693 | 0.5399 | 0.5021 | 1965 | 0.3462 | 2261 |
| M3 symmetric uncalibrated | Tie | 0.4641 | 0.3277 | 0.3842 | 1776 | 0.3089 | 1254 |
| M3 symmetric calibrated | A wins | 0.5004 | 0.5568 | 0.5271 | 2006 | 0.3455 | 2232 |
| M3 symmetric calibrated | B wins | 0.4693 | 0.5399 | 0.5021 | 1965 | 0.3470 | 2261 |
| M3 symmetric calibrated | Tie | 0.4641 | 0.3277 | 0.3842 | 1776 | 0.3075 | 1254 |
| E1 uncalibrated | A wins | 0.4280 | 0.5379 | 0.4767 | 2006 | 0.3513 | 2521 |
| E1 uncalibrated | B wins | 0.4848 | 0.3644 | 0.4160 | 1965 | 0.3165 | 1477 |
| E1 uncalibrated | Tie | 0.4334 | 0.4268 | 0.4301 | 1776 | 0.3322 | 1749 |
| E1 calibrated | A wins | 0.4280 | 0.5379 | 0.4767 | 2006 | 0.3467 | 2521 |
| E1 calibrated | B wins | 0.4848 | 0.3644 | 0.4160 | 1965 | 0.3205 | 1477 |
| E1 calibrated | Tie | 0.4334 | 0.4268 | 0.4301 | 1776 | 0.3328 | 1749 |
| E2 uncalibrated | A wins | 0.4848 | 0.4676 | 0.4760 | 2006 | 0.3347 | 1935 |
| E2 uncalibrated | B wins | 0.4695 | 0.4499 | 0.4595 | 1965 | 0.3329 | 1883 |
| E2 uncalibrated | Tie | 0.4225 | 0.4589 | 0.4399 | 1776 | 0.3325 | 1929 |
| E2 calibrated | A wins | 0.4848 | 0.4676 | 0.4760 | 2006 | 0.3345 | 1935 |
| E2 calibrated | B wins | 0.4695 | 0.4499 | 0.4595 | 1965 | 0.3330 | 1883 |
| E2 calibrated | Tie | 0.4225 | 0.4589 | 0.4399 | 1776 | 0.3325 | 1929 |
| E3 uncalibrated | A wins | 0.4380 | 0.5862 | 0.5014 | 2006 | 0.3552 | 2685 |
| E3 uncalibrated | B wins | 0.5179 | 0.3165 | 0.3929 | 1965 | 0.3044 | 1201 |
| E3 uncalibrated | Tie | 0.4154 | 0.4352 | 0.4251 | 1776 | 0.3404 | 1861 |
| E3 calibrated | A wins | 0.4380 | 0.5862 | 0.5014 | 2006 | 0.3483 | 2685 |
| E3 calibrated | B wins | 0.5179 | 0.3165 | 0.3929 | 1965 | 0.3125 | 1201 |
| E3 calibrated | Tie | 0.4154 | 0.4352 | 0.4251 | 1776 | 0.3392 | 1861 |
| E4 uncalibrated | A wins | 0.4966 | 0.4706 | 0.4832 | 2006 | 0.3301 | 1901 |
| E4 uncalibrated | B wins | 0.4842 | 0.4595 | 0.4715 | 1965 | 0.3291 | 1865 |
| E4 uncalibrated | Tie | 0.4134 | 0.4611 | 0.4360 | 1776 | 0.3408 | 1981 |
| E4 calibrated | A wins | 0.4966 | 0.4706 | 0.4832 | 2006 | 0.3305 | 1901 |
| E4 calibrated | B wins | 0.4842 | 0.4595 | 0.4715 | 1965 | 0.3296 | 1865 |
| E4 calibrated | Tie | 0.4134 | 0.4611 | 0.4360 | 1776 | 0.3399 | 1981 |

Confusion matrices use actual rows and predicted columns in A/B/tie order.

- M0 uncalibrated: [[2006, 0, 0], [1965, 0, 0], [1776, 0, 0]]
- M1 uncalibrated: [[2006, 0, 0], [1965, 0, 0], [1776, 0, 0]]
- M2 uncalibrated: [[1092, 584, 330], [597, 993, 375], [618, 631, 527]]
- M2 calibrated: [[1092, 584, 330], [597, 993, 375], [618, 631, 527]]
- M3 uncalibrated: [[1107, 553, 346], [563, 1019, 383], [593, 598, 585]]
- M3 calibrated: [[1107, 553, 346], [563, 1019, 383], [593, 598, 585]]
- M3 symmetric uncalibrated: [[1117, 567, 322], [554, 1061, 350], [561, 633, 582]]
- M3 symmetric calibrated: [[1117, 567, 322], [554, 1061, 350], [561, 633, 582]]
- E1 uncalibrated: [[1079, 436, 491], [749, 716, 500], [693, 325, 758]]
- E1 calibrated: [[1079, 436, 491], [749, 716, 500], [693, 325, 758]]
- E2 uncalibrated: [[938, 520, 548], [515, 884, 566], [482, 479, 815]]
- E2 calibrated: [[938, 520, 548], [515, 884, 566], [482, 479, 815]]
- E3 uncalibrated: [[1176, 311, 519], [774, 622, 569], [735, 268, 773]]
- E3 calibrated: [[1176, 311, 519], [774, 622, 569], [735, 268, 773]]
- E4 uncalibrated: [[944, 491, 571], [471, 903, 591], [486, 471, 819]]
- E4 calibrated: [[944, 491, 571], [471, 903, 591], [486, 471, 819]]

## Response-order sensitivity

Class consistency compares argmax after class remapping. Oriented hard consistency instead remaps the hard swapped class and may differ when A/B are exactly tied. TV is half the sum of absolute probability differences; positive directional position-A contrast is mean p_A minus swapped q_B. Symmetric averaging followed by positive scalar temperature scaling is equivariant by construction.

| Variant | Swap consistency | Oriented hard consistency | Exact A/B max ties | Mean TV | Median TV | P95 TV | Max TV | Position A effect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 uncalibrated | 100.00% | 0.00% | 5747 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000000 |
| M1 uncalibrated | 0.00% | 0.00% | 0 | 0.007178 | 0.007178 | 0.007178 | 0.007178 | +0.007178 |
| M2 uncalibrated | 65.30% | 65.30% | 0 | 0.097737 | 0.089646 | 0.196687 | 0.369008 | +0.007852 |
| M2 calibrated | 65.30% | 65.30% | 0 | 0.095778 | 0.087975 | 0.192582 | 0.362850 | +0.007688 |
| M3 uncalibrated | 70.04% | 70.04% | 0 | 0.096970 | 0.088874 | 0.197424 | 0.357274 | +0.007870 |
| M3 calibrated | 70.04% | 70.04% | 0 | 0.093152 | 0.085494 | 0.188849 | 0.342635 | +0.007558 |
| M3 symmetric uncalibrated | 100.00% | 99.95% | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000000 |
| M3 symmetric calibrated | 100.00% | 99.95% | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000000 |
| E1 uncalibrated | 57.09% | 57.09% | 0 | 0.102840 | 0.085547 | 0.248579 | 0.781254 | +0.033173 |
| E1 calibrated | 57.09% | 57.09% | 0 | 0.074540 | 0.062432 | 0.177914 | 0.604429 | +0.025230 |
| E2 uncalibrated | 100.00% | 99.98% | 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000000 |
| E2 calibrated | 100.00% | 99.98% | 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000000 |
| E3 uncalibrated | 60.31% | 60.31% | 0 | 0.091771 | 0.071690 | 0.230410 | 0.797634 | +0.050143 |
| E3 calibrated | 60.31% | 60.31% | 0 | 0.066537 | 0.052794 | 0.163990 | 0.635975 | +0.035356 |
| E4 uncalibrated | 100.00% | 100.00% | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000000 |
| E4 calibrated | 100.00% | 100.00% | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | +0.000000 |

Class-conditional direction and TV results and the 15 reliability bins for every variant are retained in final_evaluation_metrics.json.

## Verbosity-related behavior

Original word lengths exclude synthetic markers. The longer-response prediction rate on the human-decisive unequal-length subset counts predicted ties in the denominator. The model-own-decisive subset contains all unequal-length comparisons where the model predicts A or B.

| Variant | Human decisive n | Human longer wins | Model longer wins same subset | Difference | Model decisive n | Own decisive longer wins | Mean longer probability |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 uncalibrated | 3929 | 61.59% | 49.48% | -12.12% | 5651 | 49.48% | 33.33% |
| M1 uncalibrated | 3929 | 61.59% | 49.48% | -12.12% | 5651 | 49.48% | 34.55% |
| M2 uncalibrated | 3929 | 61.59% | 58.13% | -3.46% | 4479 | 69.88% | 39.42% |
| M2 calibrated | 3929 | 61.59% | 58.13% | -3.46% | 4479 | 69.88% | 39.30% |
| M3 uncalibrated | 3929 | 61.59% | 61.95% | +0.36% | 4409 | 74.91% | 41.01% |
| M3 calibrated | 3929 | 61.59% | 61.95% | +0.36% | 4409 | 74.91% | 40.70% |
| M3 symmetric uncalibrated | 3929 | 61.59% | 65.87% | +4.28% | 4470 | 77.58% | 41.02% |
| M3 symmetric calibrated | 3929 | 61.59% | 65.87% | +4.28% | 4470 | 77.58% | 41.38% |
| E1 uncalibrated | 3929 | 61.59% | 48.99% | -12.60% | 3964 | 63.85% | 36.75% |
| E1 calibrated | 3929 | 61.59% | 48.99% | -12.60% | 3964 | 63.85% | 35.79% |
| E2 uncalibrated | 3929 | 61.59% | 51.79% | -9.80% | 3790 | 69.89% | 36.80% |
| E2 calibrated | 3929 | 61.59% | 51.79% | -9.80% | 3790 | 69.89% | 36.43% |
| E3 uncalibrated | 3929 | 61.59% | 48.92% | -12.67% | 3855 | 65.65% | 36.94% |
| E3 calibrated | 3929 | 61.59% | 48.92% | -12.67% | 3855 | 65.65% | 35.96% |
| E4 uncalibrated | 3929 | 61.59% | 50.75% | -10.84% | 3744 | 70.14% | 36.93% |
| E4 calibrated | 3929 | 61.59% | 50.75% | -10.84% | 3744 | 70.14% | 36.42% |

All five frozen signed response-length bins and their human/model class distributions, performance, consistency and TV are included in the aggregate JSON. These are descriptive associations with original length; they do not establish a causal verbosity effect.

## Paired group bootstrap

2,000 resamples of the 5,101 existing normalized-prompt groups with replacement, seed 271828. Negative loss or TV difference favors the first listed intervention. Percentile intervals measure evaluation-sample uncertainty, not independent training-seed variability.

| Prespecified comparison | Loss difference | 95% CI | TV difference | 95% CI |
|---|---:|---|---:|---|
| E3 minus E1 (uncalibrated) | -0.005885 | [-0.010651, -0.001013] | -0.011069 | [-0.013964, -0.008327] |
| E2 minus E1 (uncalibrated) | -0.012859 | [-0.017519, -0.008707] | -0.102840 | [-0.105637, -0.100158] |
| E4 minus E3 (uncalibrated) | -0.008985 | [-0.012657, -0.005406] | -0.091771 | [-0.094010, -0.089559] |
| E4 minus E1 (uncalibrated) | -0.014870 | [-0.020552, -0.009603] | -0.102840 | [-0.105637, -0.100158] |
| E4 minus M3 (uncalibrated) | +0.003882 | [-0.005283, +0.012919] | -0.096970 | [-0.098515, -0.095409] |
| E4 minus E2 (uncalibrated) | -0.002010 | [-0.005305, +0.001532] | +0.000000 | [+0.000000, +0.000000] |
| E4 minus M3 symmetric (uncalibrated) | +0.012705 | [+0.003879, +0.021462] | +0.000000 | [+0.000000, +0.000000] |
| E3 minus E1 (calibrated) | -0.006164 | [-0.009485, -0.002739] | -0.008003 | [-0.010038, -0.006085] |
| E2 minus E1 (calibrated) | -0.008811 | [-0.012326, -0.005494] | -0.074540 | [-0.076481, -0.072652] |
| E4 minus E3 (calibrated) | -0.005663 | [-0.008622, -0.002769] | -0.066537 | [-0.068128, -0.064977] |
| E4 minus E1 (calibrated) | -0.011827 | [-0.016201, -0.007653] | -0.074540 | [-0.076481, -0.072652] |
| E4 minus M3 (calibrated) | +0.002555 | [-0.005781, +0.010691] | -0.093152 | [-0.094637, -0.091658] |
| E4 minus E2 (calibrated) | -0.003015 | [-0.005754, -0.000151] | +0.000000 | [+0.000000, +0.000000] |
| E4 minus M3 symmetric (calibrated) | +0.011077 | [+0.002863, +0.019310] | +0.000000 | [+0.000000, +0.000000] |
| M2 calibrated minus uncalibrated | -0.000057 | [-0.000242, +0.000138] | -0.001959 | [-0.001995, -0.001923] |
| M3 calibrated minus uncalibrated | -0.000390 | [-0.000845, +0.000043] | -0.003819 | [-0.003887, -0.003748] |
| M3 symmetric calibrated minus uncalibrated | -0.000089 | [-0.000556, +0.000391] | +0.000000 | [+0.000000, +0.000000] |
| E1 calibrated minus uncalibrated | -0.004760 | [-0.008069, -0.001186] | -0.028300 | [-0.029206, -0.027461] |
| E2 calibrated minus uncalibrated | -0.000712 | [-0.001788, +0.000500] | +0.000000 | [+0.000000, +0.000000] |
| E3 calibrated minus uncalibrated | -0.005039 | [-0.008279, -0.001435] | -0.025234 | [-0.025885, -0.024584] |
| E4 calibrated minus uncalibrated | -0.001717 | [-0.003338, +0.000000] | +0.000000 | [+0.000000, +0.000000] |

## Computational cost

Batch size 8, five warmups and 30 timed iterations. GPU inference synchronized before and after each batch, including padding, transfers and softmax; tokenization excluded. Classical timings include feature extraction, except constant references. Calibrated transformer cost is reported as two measured components: GPU base inference and local float64 scalar scaling. No end-to-end calibrated GPU latency is claimed.

| Variant | Base/total median ms per batch | P95 ms | Examples/s | Local scalar median ms (GPU variants) |
|---|---:|---:|---:|---:|
| M0 uncalibrated | 0.008 | 0.010 | 892857.12 | — |
| M1 uncalibrated | 0.008 | 0.009 | 992145.51 | — |
| M2 uncalibrated | 17.486 | 22.289 | 485.07 | — |
| M2 calibrated | 14.599 | 24.128 | 533.98 | — |
| M3 uncalibrated | 17.336 | 26.548 | 468.54 | — |
| M3 calibrated | 10.714 | 20.956 | 635.79 | — |
| M3 symmetric uncalibrated | 30.714 | 54.409 | 245.19 | — |
| M3 symmetric calibrated | 36.522 | 51.738 | 222.13 | — |
| E1 uncalibrated | 32.206 | 32.301 | 248.51 | — |
| E1 calibrated | 32.206 | 32.301 | 248.51 | 0.11395 |
| E2 uncalibrated | 64.701 | 64.948 | 123.69 | — |
| E2 calibrated | 64.701 | 64.948 | 123.69 | 0.13705 |
| E3 uncalibrated | 32.299 | 32.398 | 247.92 | — |
| E3 calibrated | 32.299 | 32.398 | 247.92 | 0.11315 |
| E4 uncalibrated | 64.631 | 64.890 | 123.84 | — |
| E4 calibrated | 64.631 | 64.890 | 123.84 | 0.14295 |

GPU Tesla V100-PCIE-32GB; allocation 178s (0.0494 GPU-hours), eligible wait 3s, exit code 0. Python GPU invocation 166.42s. Classical local invocation 29.42s, CPU metrics and bootstrap 14.38s. Hardware and software details are preserved in JSON.

## Research interpretation

- E3 minus E1 (uncalibrated): loss difference -0.005885, CI [-0.010651, -0.001013] (lower); TV difference -0.011069.
- E2 minus E1 (uncalibrated): loss difference -0.012859, CI [-0.017519, -0.008707] (lower); TV difference -0.102840.
- E4 minus E3 (uncalibrated): loss difference -0.008985, CI [-0.012657, -0.005406] (lower); TV difference -0.091771.
- E4 minus E1 (uncalibrated): loss difference -0.014870, CI [-0.020552, -0.009603] (lower); TV difference -0.102840.
- E4 minus M3 (uncalibrated): loss difference +0.003882, CI [-0.005283, +0.012919] (uncertain direction); TV difference -0.096970.
- E4 minus E2 (uncalibrated): loss difference -0.002010, CI [-0.005305, +0.001532] (uncertain direction); TV difference +0.000000.
- E4 minus M3 symmetric (uncalibrated): loss difference +0.012705, CI [+0.003879, +0.021462] (higher); TV difference +0.000000.
- E3 minus E1 (calibrated): loss difference -0.006164, CI [-0.009485, -0.002739] (lower); TV difference -0.008003.
- E2 minus E1 (calibrated): loss difference -0.008811, CI [-0.012326, -0.005494] (lower); TV difference -0.074540.
- E4 minus E3 (calibrated): loss difference -0.005663, CI [-0.008622, -0.002769] (lower); TV difference -0.066537.
- E4 minus E1 (calibrated): loss difference -0.011827, CI [-0.016201, -0.007653] (lower); TV difference -0.074540.
- E4 minus M3 (calibrated): loss difference +0.002555, CI [-0.005781, +0.010691] (uncertain direction); TV difference -0.093152.
- E4 minus E2 (calibrated): loss difference -0.003015, CI [-0.005754, -0.000151] (lower); TV difference +0.000000.
- E4 minus M3 symmetric (calibrated): loss difference +0.011077, CI [+0.002863, +0.019310] (higher); TV difference +0.000000.

On the held-out sample, ordinary augmentation improves log loss and reduces mean TV with paired intervals excluding zero. The directional A-position contrast increases with augmentation despite lower average discrepancy. Symmetric inference improves both transformer checkpoints and achieves probability-level TV zero. Calibrated symmetric M3 has the lowest observed log loss; the calibrated E4 versus M3 symmetric loss interval is positive. All fixed configurations are preserved without test-based selection.
Temperature scaling lowers all seven observed log losses without altering hard-label accuracy. The E1 and E3 loss improvements have paired intervals excluding zero; the other calibration-specific loss intervals include zero. E2, E4 and ordinary M3 ECE increase, and M2 Brier increases slightly.
The human longer-response win rate is 61.59% among 3,929 decisive unequal-length rows. E1 and E3 ordinary predicted rates are 48.99% and 48.92%, calibrated E4 is 50.75%, and calibrated symmetric M3 is 65.87%, including predicted ties in the denominator. These differences are observational.
Symmetric configurations maintain probability-level agreement by construction; consistency alone does not establish correctness or fairness. The main E1/E3 experiment matched training budget, initialization, sampler, hardware and software at one seed. Earlier budget selection used different A100/V100 environments. Calibration is fitted on the independent reserve and evaluated here without adjustment. No additional tuning, model selection or deployment took place.

## Reproduction

~~~text
.venv/Scripts/python.exe -B -m src.verify_final --output models/final-evaluation/integrity.json
.venv-transformer/Scripts/python.exe -B -m unittest discover -s tests
python -B -m src.heldout_gpu --config config/calibration_v1.json --temperatures config/temperatures_v1.json --checkpoint checkpoint --standard two_epoch_run_v100 --augmented augmented_run --test test.jsonl.gz --cache cache --output final_evaluation_run
.venv/Scripts/python.exe -B -m src.run_final_evaluation classical --test data/splits/test.jsonl.gz --temperatures config/temperatures_v1.json --classical models/baseline --artifacts models/final-evaluation --report reports/final_evaluation_metrics.json
.venv/Scripts/python.exe -B -m src.run_final_evaluation evaluate --test data/splits/test.jsonl.gz --temperatures config/temperatures_v1.json --classical models/baseline --artifacts models/final-evaluation --report reports/final_evaluation_metrics.json
.venv/Scripts/python.exe -B -m src.report_final --metrics reports/final_evaluation_metrics.json --report reports
~~~