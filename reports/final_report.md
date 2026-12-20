# PreferenceRank: A Bias-Aware Framework for Human Preference Prediction through Response-Swap Augmentation, Symmetric Inference and Probability Calibration

Technical research report | December 20, 2026

## Abstract

PreferenceRank predicts probabilities for A wins, B wins and tie conditional on a prompt and two candidate language-model responses. The study uses 57,470 deduplicated Arena comparisons, leakage-aware prompt grouping and a controlled two-epoch DeBERTa-v3-small experiment. On 5,747 held-out comparisons, calibrated symmetric enhanced logistic regression achieves the lowest observed multiclass log loss (1.028018; accuracy 48.03%), while calibrated symmetric augmented DeBERTa achieves 1.039095 (46.39%). Ordinary response-swap augmentation reduced log loss by 0.005885 and mean total variation by 0.011069 on the held-out sample, with paired prompt-group bootstrap intervals excluding zero. Directional A-slot contrast nevertheless increased. Symmetric probability averaging guarantees zero mapped discrepancy. Temperature scaling reduced all seven eligible observed test losses, although calibration metrics did not uniformly improve. The frozen local CPU inference engine and interactive application demonstrate both prediction and uncertainty. The report documents negative results and single-seed, observational limitations.

Keywords: human preference prediction, Chatbot Arena, TF-IDF, DeBERTa, response-order equivariance, calibration, group bootstrap.

## 1. Introduction and related work

Open-ended language-model responses differ in relevance, style, factual content and completeness. Pairwise human judgment complements fixed-answer evaluation. Chatbot Arena collects crowdsourced comparisons for ranking assistants [1]. PreferenceRank learns a conditional distribution of observed votes using response text rather than model identity. Its central concern is whether predictions change when identical candidates exchange positions. Prior LLM-as-a-judge work examines position and verbosity sensitivity [2]. Here the evaluator is a supervised three-class predictor.

The research questions are: (1) How competitive are sparse text and numerical features against a fine-tuned cross-encoder? (2) Does response-swap augmentation improve the matched training-budget experiment? (3) How do symmetric inference and independent temperature scaling change loss, order sensitivity and calibration? (4) Can the frozen models run locally with transparent paired-orientation explanations? Contributions are a reproducible grouped data pipeline, a balanced truncation audit, a matched factorial comparison, independent calibration, paired group-bootstrap intervals and a verified CPU application.

TF-IDF follows established term weighting [3]. Transformer attention [4], bidirectional pretraining [5], and disentangled representations [6] [7] motivate the contextual predictor. Scalar temperature scaling follows [8]. Resampling adapts standard bootstrap methodology [9] to repeated prompts. These are established methods applied to Arena preference prediction.

### Problem formulation

Let x=(u,a,b) be aligned ordered user and candidate turns. The target y is 0 for A wins, 1 for B wins and 2 for tie. Model scores z become a distribution on the three-class simplex. Standard cross-entropy is minimized; the primary evaluation measure is mean negative natural log likelihood of the human vote.

$$
p_k(x)=\frac{\exp z_k}{\sum_{j=0}^2\exp z_j},\quad \sum_k p_k=1,\qquad \mathcal L=-\frac1N\sum_i\log p_{i,y_i}.
$$

Accuracy counts correct argmax decisions. Macro F1 weights each class equally, making tie weakness visible. Precision and recall measure predicted and actual class recovery. Undefined class scores are zero. Confidence is max probability; entropy measures dispersion in nats. The semantic tie class is distinct from exact A/B maximum-probability ambiguity.

$$
\mathrm{Acc}=N^{-1}\sum_i\mathbf1\{\hat y_i=y_i\},\quad F_{1,\mathrm{macro}}=\tfrac13\sum_k\frac{2P_kR_k}{P_k+R_k},\quad H(p)=-\sum_kp_k\log p_k.
$$

## 2. Dataset and exploratory analysis

The LMSYS Chatbot Arena Human Preference Predictions Kaggle CSV [10] contains 57,477 rows, nine columns and a 190.7 MiB pandas footprint. One-hot targets are valid in every row; no CSV missing cells or malformed JSON cells were observed. There are 49,938 single-turn and 7,539 multi-turn comparisons, maximum 36 turns, and no turn-count mismatches. Exact decoded prompts recur in 3,118 groups covering 8,861 observations. There are 64 model names and 1,275 unordered matchups, used only for audit.

**Table 1. Raw CSV target distribution.**

| Class | Count | Share |
| --- | --- | --- |
| A wins | 20,064 | 34.91% |
| B wins | 19,652 | 34.19% |
| Tie | 17,761 | 30.90% |

![Figure 1](figures/eda/class_distribution.png) ![Figure 1](figures/eda/prompt_turns.png)

*Figure 1. Raw CSV class and prompt-turn distributions.*

**Table 2. Raw measurable text fields, whitespace-separated words.**

| Field | Median chars | Median words | P99 words | Max words |
| --- | --- | --- | --- | --- |
| Prompt | 91 | 16 | 666 | 4,809 |
| Response A | 1,036 | 169 | 1,029 | 9,184 |
| Response B | 1,043 | 171 | 1,045.4 | 8,173 |

In 57,316 measurable comparisons the longer candidate won 24,046 of 39,171 decisive unequal-length votes (61.39%). The denominator including 17,117 unequal-length ties gives 42.72%; 1,028 rows had equal lengths. A/B raw vote gap is +0.72 percentage points. Length and preference associations are observational and may reflect quality, model mix or difficulty.

## 3. Preprocessing and leakage-aware splitting

![Figure 2](figures/eda/text_lengths.png) ![Figure 2](figures/eda/length_gap_outcomes.png)

*Figure 2. Raw dataset length distributions and outcomes by signed response-length gap.*

Safe json.loads validates nonempty arrays and alignment. Null response turns become [MISSING_RESPONSE]; whitespace-only turns become [BLANK_TURN]. The 161 strict string-array failures included 60 A wins, 51 B wins and 50 ties; 70 had nulls in both candidates. Null turns total 120 A and 126 B; blank turns total 5 prompt, 31 A, 35 B. Nonblank text preserves case, punctuation, Markdown, indentation and ordered roles. Seven exact copies across columns except ID were removed. The vote is part of duplicate identity, preserving conflicting judgments. One otherwise identical comparison had differing votes.

The separate normalized group prompt applies Unicode NFC and line-ending normalization, retaining case, whitespace and turn boundaries. A SHA-256 hash identifies each canonical prompt array. A second fingerprint hashes the prompt and sorted pair of assistant-turn arrays, excluding model names, ID and vote; swapped comparisons hash identically. StratifiedGroupKFold (10 folds, shuffle, seed 42) assigns 0–7 train, 8 validation and 9 test. Validation is further group-stratified with folds 0–6 development and 7–9 calibration. All ID, prompt group and fingerprint overlaps are zero. Semantic paraphrases may still cross partitions.

**Table 3. Frozen partitions of 57,470 comparisons.**

| Partition | Rows | Groups | A | B | Tie |
| --- | --- | --- | --- | --- | --- |
| Train | 45,977 | 41,485 | 16050 | 15720 | 14207 |
| Development | 4,022 | 3,621 | 1405 | 1375 | 1242 |
| Calibration | 1,724 | 1,527 | 602 | 589 | 533 |
| Held-out | 5,747 | 5,101 | 2006 | 1965 | 1776 |

Compressed JSON Lines stores role-separated candidate conversations and integer targets; audit metadata and ID-bearing manifests are separate and ignored by Git. Training alone fits feature extraction; development selects budget, calibration fits the scalar temperatures and held-out data remains frozen until final evaluation.

## 4. Classical preference models

M0 assigns one third per class; M1 uses training priors 0.349088/0.341910/0.309002. M2 shares a training-fitted 20,000-feature TF-IDF vocabulary across prompt and candidates, with case-preserving unigrams/bigrams, min_df=3, sublinear term frequency, smoothed IDF and L2 normalization. A standard smoothed weight before normalization is

$$
w_{t,d}=(1+\log\mathrm{tf}_{t,d})\left[1+\log\frac{1+n}{1+\mathrm{df}_t}\right],\quad \mathrm{tf}_{t,d}>0.
$$

The feature vector concatenates prompt, A, B and signed A minus B sparse text blocks. The difference block changes the regularized parameterization without adding independent text information. M3 adds eight standardized measurements: log1p A/B word lengths, log length ratio, prompt-A and prompt-B cosine similarity, their difference, A-B cosine and turn count. Inserted markers are excluded from word counts. Zero-vector cosine is zero. Scaler and vocabulary see only train. The multinomial logistic model uses score W phi(x)+b and L2 weight penalization. A conventional objective is

$$
\min_{W,b}\left[-\sum_i\log p_{i,y_i}+\frac1{2C}\|W\|_F^2\right].
$$

Scikit-learn L-BFGS uses max_iter=500 and C in {0.1,1,10}; its implementation handles regularization scaling. Both models select C=0.1 at the lower search boundary. C=1/10 losses were 1.173721/1.828416 M2 and 1.166185/1.813659 M3. M3 improves M2 by 0.006978 loss and 1.42 percentage points accuracy. Tie recall remains 32.37% and F1 0.3748. The numerical block is an ablation as a whole, with no isolated feature attribution.

**Table 4. Development baseline results, 4,022 rows.**

| Model | Loss | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| M0 | 1.098612 | 34.93% | 0.1726 |
| M1 | 1.097201 | 34.93% | 0.1726 |
| M2 | 1.048005 | 45.28% | 0.4438 |
| M3 | 1.041027 | 46.69% | 0.4582 |

![Figure 3](figures/baseline/model_comparison.png) ![Figure 3](figures/baseline/m3_confusion.png)

*Figure 3. Development model comparison and M3 confusion matrix (actual rows, predicted columns).*

## 5. Contextual architecture and transfer learning

M2 training has 45,977 × 80,000 entries, 25,052,935 nonzeros (0.681%), and 286.9 MiB CSR buffers compared with approximately 27.4 GiB dense float64. M3 adds eight dimensions and uses 291.1 MiB. The local 15.73 GiB RAM makes sparsity crucial. TF-IDF captures short lexical overlap but loses most punctuation, single-character code tokens and long-range semantics.

The cross-encoder combines both candidate responses and the shared prompt in one DeBERTa-v3-small encoder. Attention permits interactions between all retained tokens. Standard scaled dot-product attention computes

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k})V.
$$

DeBERTa separates content and relative positions. A schematic disentangled score combines content-to-content, content-to-position and position-to-content interactions with relative index delta; normalization and clipping are handled by the encoder [6].

$$
e_{ij}=q_i^c(k_j^c)^\top+q_i^c(k_{\delta(i,j)}^r)^\top+q_{\delta(j,i)}^r(k_j^c)^\top.
$$

DeBERTaV3 pretraining uses replaced-token detection and gradient-disentangled embedding sharing [7]. PreferenceRank fine-tunes all 141,897,219 parameters of the released checkpoint, with a three-class context pooler/classifier using the first token. The pinned revision a36c739020e01763fe789b4b85e2df55d6180012 and original SentencePiece tokenizer are checksum-verified. Newly initialized pooler/classifier weights are expected.

### Balanced input architecture

A shared prompt occurs once per turn, followed by A and B segments with equal-length role-header tokens and pretrained separators. Content and structural tokens are tokenized separately. The actual slow tokenizer preserves source behavior on unusual characters. Dynamic padding excludes pads from attention. Input preparation is balanced by response role; the encoder can still respond to positional labels.

**Figure 4. Contextual cross-encoder architecture.** aligned user/A/B turns → tokenization and balanced truncation → pretrained DeBERTa encoder → first-token pooler → three-class classifier → softmax.

## 6. Balanced truncation and training protocol

Reserve structural markers and minima, dropping oldest complete aligned triplets only if needed. Approximately one third of available contents is reserved for prompts and the rest fairly divided between candidate responses. Short roles release unused budget; allocation across turns redistributes leftovers toward recent turns. Long partially retained segments preserve prefix/suffix with a cut cue. A leftover when both candidates overflow is assigned to prompt or unused, avoiding position-specific rounding.

**Table 5. Training tokenizer audit (45,977 comparisons).**

| Limit | Truncated | Prompt | A kept | B kept | Dropped | Swap OK |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 76.23% | 90.40% | 57.39% | 57.23% | 3 | 45977 |
| 512 | 51.15% | 95.65% | 80.42% | 80.42% | 0 | 45977 |

![Figure 5](figures/transformer_data/token_lengths.png) ![Figure 5](figures/transformer_data/token_retention.png)

*Figure 5. Training-only lengths and retained content. Median full sequence 526 tokens, maximum 16,460.*

At 512 tokens each response retains 80.42% on average versus roughly 57.3% at 256; zero whole-turn drops and all training swaps preserve mapped retained content. Equal roles do not imply identical retention fractions for different original lengths. Important middle context can be lost.

Full training uses FP16 autocast and GradScaler, AdamW LR 2e-5, weight decay 0.01 on eligible tensors, clip 1.0, microbatch 8, accumulation 2, effective batch 16, seed 42, linear warmup/decay. Biases and one-dimensional tensors avoid decay. Each microbatch mean loss is weighted by its actual size over effective batch size, including the final partial batch. Unscale precedes clipping and optimizer update; scheduler advances after successful updates. The preliminary V100 benchmark at 512/8 measured 75.32 examples/s and 5.473 GiB reserved on maximum-length synthetic input. An isolated glibc-compatible V100 Python 3.10 / torch 2.3.1+cu121 / Transformers 4.46.3 / NumPy 1.26.4 stack resolved node compatibility issues.

## 7. Transformer underperformance diagnostic

The one-epoch A100 run completed 45,977 exposures, 2,874 updates, zero skipped updates, 18,034,698 nonpadding tokens and loss 1.086437. Throughput 134.14 examples/s and peak allocated/reserved 4.900/5.297 GiB; allocated wall time 722 s. Its development performance was weaker than M3 and temporarily concentrated predictions in A and tie, giving zero B predictions at halfway before recovery.

**Table 6. One-epoch development checkpoints.**

| Updates | Loss | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| 719 | 1.089729 | 36.75% | 0.3275 |
| 1437 | 1.090975 | 36.90% | 0.2922 |
| 2156 | 1.083072 | 37.39% | 0.3237 |
| 2874 | 1.081580 | 38.56% | 0.3843 |

![Figure 6](figures/transformer_baseline/development_curves.png) ![Figure 6](figures/transformer_diagnostic/small_subset_learning.png)

*Figure 6. Development trajectory and 128-example in-sample memorization diagnostic.*

The audit matched 102 pretrained encoder tensors exactly, reproduced the initial state hash, and confirmed 141,897,219 trainable parameters in 106 optimizer tensors. Tokenizer 128,001 entries fit 128,100 embedding rows. Expected newly initialized classification/pooler parameters and unused pretraining heads explained loading keys. Gradients were nonzero, parameters changed throughout the encoder, median pre-clip norm 2.603, clipping frequency 97.49%. The V100 128-example diagnostic (43 A,43 B,42 tie) reached 98.44% in-sample accuracy, loss 0.060600 at 100 updates from 32.81% and 1.110421. This demonstrates learning capacity under fallback setup, without establishing generalization. The original diagnostic did not establish underfitting or overfitting. M3 leads on truncated and untruncated subgroups; largest gap among strongly unequal lengths. Explicit cues, budget, truncation and human-label uncertainty remain plausible hypotheses.

## 8. Controlled training budget and swap augmentation

The two-epoch restart used the original initialization and first-epoch order, a second deterministic permutation, 575 warmup updates and complete linear decay. Final development loss 1.065031 improved one epoch by 0.016549, surpassing the predefined threshold 1.076580. Different A100/V100 hardware/software and schedule confound this budget comparison. The main matched E1/E3 study used the same V100 family, software, initialization, exact sample order, 512-token limits and optimization budget. E2/E4 apply symmetric inference to E1/E3 respectively, requiring only two checkpoints.

![Figure 7](figures/transformer_two_epoch/budget_comparison.png)

*Figure 7. Development-only budget comparison with M3 reference. Hardware/software confound the one- versus two-epoch comparison.*

E3 replacement-style augmentation independently swaps candidates on each training exposure with probability 0.5, seed 20261219. Let S exchange candidate order and pi remap 0 to 1, 1 to 0 and 2 to 2. No extra exposures are introduced.

$$
(x_i^\prime,y_i^\prime)=\begin{cases}(Sx_i,\pi(y_i)),&R_i=1,\\(x_i,y_i),&R_i=0,\end{cases}\quad R_i\sim\mathrm{Bernoulli}(0.5).
$$

E3 swapped 23,090 exposures in epoch one and 23,122 in epoch two (46,212 of 91,954; 50.26%). Both runs completed 5,748 successful updates, zero skipped, 36,069,396 nonpadding tokens. A preflight restored original weights and RNG. E3 resumed safely at update 5,030 due to a scheduler time limit.

**Table 7. Measured main training runs.**

| Run | Loss | Examples/s | Allocated s | GPU hours |
| --- | --- | --- | --- | --- |
| E1 | 1.069744 | 66.40 | 1,596 | 0.4433 |
| E3 | 1.067920 | 66.53 | 1,814 | 0.5039 |

E3 total allocation includes paired inference; training allocation/process time 1,689 s (0.4692 GPU-hours). E1 peak allocated/reserved 4.915/5.523 GiB; E3 4.911/5.840 GiB measured on resumed invocation only. Allocation time differs from timed training/evaluation interval. No private scheduler/account detail is reproduced.

## 9. Symmetric inference and mathematical equivariance

Let f be any base classifier and S exchange candidates. The permutation P maps swapped probabilities back to original labels, P(p_A,p_B,p_T)=(p_B,p_A,p_T). Both S and P are involutions. Symmetric inference averages the two probability vectors after remapping.

$$
g(x)=\tfrac12[f(x)+Pf(Sx)].
$$

Proof: evaluate the same operation on Sx, use S squared equal to identity and P squared equal to identity. This equals P applied to g(x). Hence A/B probabilities exchange and tie probability remains unchanged for a deterministic predictor. Positive scalar temperature scaling commutes with the same permutation, preserving the property.

$$
\begin{aligned}g(Sx)&=\tfrac12[f(Sx)+Pf(x)]\\&=P\,\tfrac12[f(x)+Pf(Sx)]=Pg(x).\end{aligned}
$$

**Figure 8. Frozen inference pipeline.** validated prompt and responses → original and exchanged orientation → same frozen predictor → class remap → mean → frozen temperature → probabilities, uncertainty and TV.

Symmetry guarantees probability-level order equivariance, with no mathematical guarantee of universal fairness, factual correctness or improved accuracy for each comparison. Deterministic hard argmax can break oriented agreement at an exact A/B maximum tie. Mapped consistency compares argmax after remapping the probability vector; oriented hard consistency remaps the hard swapped class. Deployment returns ambiguity and maximal classes. The semantic class tie is separate.

## 10. Calibration and uncertainty methodology

One positive scalar temperature per eligible configuration is fitted in float64 on the independent 1,724-row calibration reserve by minimizing its NLL. Ordinary transformer logits or log probabilities define scores; symmetric averaging precedes scaling. Probability inputs use the frozen floor. The transform is [8]

$$
C_T(p)_k=\frac{\exp(\log p_k/T)}{\sum_j\exp(\log p_j/T)},\quad T>0.
$$

T greater than one softens probabilities, T below one sharpens. Positive T preserves order of the scores. ECE uses 15 equal-width confidence bins. Brier is the mean sum of squared three-class errors, without dividing by class count. Both quantify calibration-related behavior but neither is the NLL fitting objective.

$$
\mathrm{ECE}=\sum_{m=1}^{15}\frac{|B_m|}{N}|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)|.
$$

$$
\mathrm{Brier}=\frac1N\sum_i\sum_k(p_{ik}-\mathbf1\{y_i=k\})^2.
$$

Total variation quantifies absolute mapped probability movement. Directional position A effect instead measures signed change in the original A candidate probability. Opposing signs can cancel in the signed average.

$$
\mathrm{TV}_i=\frac12\|f(x_i)-Pf(Sx_i)\|_1,\quad D_A=\frac1N\sum_i[f_A(x_i)-f_B(Sx_i)].
$$

The paired group bootstrap samples G normalized-prompt groups with replacement, retaining all corresponding rows and repeated selections. This respects within-prompt dependence and preserves paired model comparisons. In each of 2,000 replicates, seed 271828, calculate row-weighted loss or TV differences using the same group weights for both models. Percentiles 2.5 and 97.5 form the interval [9]. They measure sample uncertainty conditional on frozen models; training-seed variability and multiple-comparison correction are not included.

$$
\Delta^{*(r)}=\frac{\sum_{g=1}^G w_g^{(r)}\sum_{i\in g}(\ell_i^{(a)}-\ell_i^{(b)})}{\sum_g w_g^{(r)}n_g},\quad CI_{95}=[Q_{.025},Q_{.975}].
$$

## 11. Development results and factorial ablation

**Table 8. Development 4,022 rows, all uncalibrated.**

| Model | Loss | Acc. | Macro F1 | Consistency | Mean TV |
| --- | --- | --- | --- | --- | --- |
| E1 | 1.065031 | 43.19% | 0.4289 | 56.81% | 0.103768 |
| E2 | 1.053433 | 44.88% | 0.4484 | 100.00% | 0.000000 |
| E3 | 1.061125 | 43.71% | 0.4311 | 60.84% | 0.091115 |
| E4 | 1.049112 | 45.50% | 0.4550 | 100.00% | 0.000000 |
| M3 | 1.041027 | 46.69% | 0.4582 | 70.11% | 0.097331 |
| M3 symmetric | 1.033147 | 48.21% | 0.4719 | 100.00% | 0.000000 |

E1 standard ordinary, E2 standard symmetric, E3 augmented ordinary and E4 augmented symmetric constitute the factorial comparison. M3 symmetric is the strongest observed development model. Ordinary augmentation reduces loss by 0.003906, but the interval [-0.009615,+0.001399] includes zero. The mean TV difference -0.012654 has 95% interval [-0.015402,-0.010017]. E2-E1 loss difference -0.011598 and E4-E3 -0.012013 have intervals excluding zero. The combined E4-E1 loss change is -0.015919 (CI [-0.022057,-0.010157]). Directional A effect rises +0.035580 to +0.049364 despite lower mean TV. E4 has one exact A/B maximum ambiguity, oriented hard consistency 99.98%, while mapped probability consistency is 100%.

![Figure 9](figures/bias_evaluation/log_loss.png) ![Figure 9](figures/bias_evaluation/tv_discrepancy.png)

*Figure 9. Development loss and response-order discrepancies.*

The measured GPU latency multipliers were E2/E1 2.02× and E4/E3 2.01×, and local CPU M3 symmetric/M3 1.52×. The results support symmetry as a useful deterministic intervention and augmentation as a learned robustness measure, with remaining directional bias. No held-out labels informed these experiments.

## 12. Reserved calibration results

**Table 9. Calibration reserve, 1,724 rows. In-sample diagnostics.**

| Model | T | NLL before | NLL after | ECE before | ECE after |
| --- | --- | --- | --- | --- | --- |
| M2 | 1.02258 | 1.040662 | 1.040637 | 0.0215 | 0.0209 |
| M3 | 1.04674 | 1.031485 | 1.031359 | 0.0218 | 0.0113 |
| M3 symmetric | 0.95181 | 1.026649 | 1.026504 | 0.0293 | 0.0267 |
| E1 | 1.43661 | 1.062519 | 1.055281 | 0.0397 | 0.0117 |
| E2 | 1.13576 | 1.042351 | 1.041439 | 0.0266 | 0.0338 |
| E3 | 1.42080 | 1.058194 | 1.050841 | 0.0398 | 0.0188 |
| E4 | 1.19121 | 1.041741 | 1.039899 | 0.0432 | 0.0361 |

All seven temperature fits converged and reduced calibration loss, with zero argmax changes. E1/E3 temperatures above 1.4 soften the largest confidences. M3 symmetric is sharpened. E2 confidence ECE increased and M2 Brier slightly increased. These are in-sample diagnostic results and do not establish independent generalization. M0 and M1 retain their original probabilities. The frozen artifact and configuration were hashed before test access.

![Figure 10](figures/calibration/reliability_diagrams.png)

*Figure 10. Independent reserve reliability curves, 15 equal-width confidence bins; marker area reflects support.*

## 13. Frozen held-out leaderboard

**Table 10. Held-out 5,747 comparisons, 5,101 prompt groups, all 16 frozen variants.**

| Configuration | Cal. | Loss | Acc. | Macro F1 | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | No | 1.098612 | 34.91% | 0.1725 | 0.6667 | 0.0157 |
| M1 | No | 1.097230 | 34.91% | 0.1725 | 0.6658 | 0.0000 |
| M2 | No | 1.041430 | 45.45% | 0.4442 | 0.6271 | 0.0172 |
| M2 | Yes | 1.041373 | 45.45% | 0.4442 | 0.6271 | 0.0161 |
| M3 | No | 1.036930 | 47.17% | 0.4634 | 0.6228 | 0.0070 |
| M3 | Yes | 1.036540 | 47.17% | 0.4634 | 0.6227 | 0.0090 |
| M3 symmetric | No | 1.028107 | 48.03% | 0.4711 | 0.6172 | 0.0165 |
| M3 symmetric | Yes | 1.028018 | 48.03% | 0.4711 | 0.6170 | 0.0109 |
| E1 | No | 1.055682 | 44.42% | 0.4409 | 0.6367 | 0.0395 |
| E1 | Yes | 1.050921 | 44.42% | 0.4409 | 0.6338 | 0.0128 |
| E2 | No | 1.042822 | 45.88% | 0.4585 | 0.6281 | 0.0194 |
| E2 | Yes | 1.042110 | 45.88% | 0.4585 | 0.6278 | 0.0226 |
| E3 | No | 1.049797 | 44.74% | 0.4398 | 0.6330 | 0.0376 |
| E3 | Yes | 1.044758 | 44.74% | 0.4398 | 0.6298 | 0.0070 |
| E4 | No | 1.040812 | 46.39% | 0.4636 | 0.6267 | 0.0243 |
| E4 | Yes | 1.039095 | 46.39% | 0.4636 | 0.6258 | 0.0277 |

The approved protocol froze nine configurations, 16 variants, class mapping, checkpoint/feature/source/temperature hashes and paired comparisons. Class counts 2,006/1,965/1,776 matched the test manifest; no source-ID, prompt group or fingerprint overlap. Paired caches for M2/M3/E1/E3 were reused. No fitting followed test access. Calibrated M3 symmetric achieved lowest loss 1.028018 (48.03% accuracy) and E4 was strongest transformer 1.039095 (46.39%). Their paired calibrated E4 minus M3 symmetric loss difference +0.011077, CI [+0.002863,+0.019310], supports the observed classical lead for these fixed predictors.

![Figure 11](figures/final_evaluation/log_loss.png)

*Figure 11. Held-out multiclass log loss before and after calibration.*

## 14. Held-out class performance and paired intervals

**Table 11. Held-out class-level performance of both deployed configurations.**

| Configuration | Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| M3 symmetric calibrated | A wins | 0.5004 | 0.5568 | 0.5271 | 2006 |
| M3 symmetric calibrated | B wins | 0.4693 | 0.5399 | 0.5021 | 1965 |
| M3 symmetric calibrated | Tie | 0.4641 | 0.3277 | 0.3842 | 1776 |
| E4 calibrated | A wins | 0.4966 | 0.4706 | 0.4832 | 2006 |
| E4 calibrated | B wins | 0.4842 | 0.4595 | 0.4715 | 1965 |
| E4 calibrated | Tie | 0.4134 | 0.4611 | 0.4360 | 1776 |

M3 symmetric leads A and B class F1, while E4 has stronger tie recall (46.11% versus 32.77%) and tie F1. The M3 symmetric confusion matrix is [[1117,567,322],[554,1061,350],[561,633,582]]; E4 [[944,491,571],[471,903,591],[486,471,819]]. Rows represent actual labels and columns predicted labels; calibration leaves these unchanged.

**Table 12. Prespecified held-out paired log-loss differences, 2,000 group draws.**

| Contrast | Difference | 95% lower | 95% upper |
| --- | --- | --- | --- |
| E3 minus E1 (uncalibrated) | -0.005885 | -0.010651 | -0.001013 |
| E2 minus E1 (uncalibrated) | -0.012859 | -0.017519 | -0.008707 |
| E4 minus E3 (uncalibrated) | -0.008985 | -0.012657 | -0.005406 |
| E4 minus E1 (uncalibrated) | -0.014870 | -0.020552 | -0.009603 |
| E4 minus E2 (uncalibrated) | -0.002010 | -0.005305 | 0.001532 |
| E4 minus E1 (calibrated) | -0.011827 | -0.016201 | -0.007653 |
| E4 minus M3 symmetric (calibrated) | 0.011077 | 0.002863 | 0.019310 |

Ordinary augmentation has a negative held-out loss interval, unlike its development interval. E4 versus E2 uncalibrated and E4 versus ordinary M3 calibrated remain uncertain; the latter CI [-0.005781,+0.010691]. Calibrated E4 versus E2 is narrowly negative [-0.005754,-0.000151]. No multiplicity adjustment or independent training seeds were used.

## 15. Supplementary experimental figures

![Figure 12](figures/final_evaluation/bootstrap_intervals.png)

*Figure 12. Frozen held-out paired prompt-group confidence intervals. Negative differences favor the first model.*

![Figure 13](figures/transformer_baseline/training_curves.png)

*Figure 13. Original one-epoch training trajectory, with training loss and optimization diagnostics.*

## 16. Position and verbosity analysis

**Table 13. Held-out response-order diagnostics.**

| Configuration | Consistency | Mean TV | Position A | A/B ties |
| --- | --- | --- | --- | --- |
| M3 uncalibrated | 70.04% | 0.096970 | 0.007870 | 0 |
| M3 symmetric calibrated | 100.00% | 0.000000 | 0.000000 | 3 |
| E1 uncalibrated | 57.09% | 0.102840 | 0.033173 | 0 |
| E2 uncalibrated | 100.00% | 0.000000 | 0.000000 | 1 |
| E3 uncalibrated | 60.31% | 0.091771 | 0.050143 | 0 |
| E4 calibrated | 100.00% | 0.000000 | 0.000000 | 0 |

E3-E1 mean TV difference -0.011069 (CI [-0.013964,-0.008327]), mapped hard consistency 57.09% to 60.31%, and directional A contrast +0.033173 to +0.050143. Mean absolute discrepancy and signed contrast can evolve in different directions. Symmetric variants have exact probability-level zero TV. M3 symmetric has three exact A/B maxima, oriented hard consistency 99.95%; E2 has one, 99.98%. M0 mapped consistency 100% and hard-oriented agreement zero follow its constant uniform distribution and deterministic hard tie rule.

![Figure 14](figures/final_evaluation/mean_tv.png) ![Figure 14](figures/final_evaluation/verbosity.png)

*Figure 14. Held-out mean TV and longer-response preference; subgroup denominator matters.*

The human longer-win rate is 61.59% on 3,929 human-decisive unequal-length test comparisons. On that same subset, predicted longer wins are 48.99% E1, 48.92% E3, 50.75% calibrated E4, and 65.87% calibrated M3 symmetric, counting predicted ties in the denominator. Model-own-decisive rates use a different denominator. Length effects are observational; quality, prompt and model mix may contribute. Symmetry cannot eliminate verbosity sensitivity or broader fairness issues.

## 17. Held-out calibration analysis

**Table 14. Held-out calibration-specific loss differences and ECE.**

| Configuration | Loss change | ECE before | ECE after | CI lower | CI upper |
| --- | --- | --- | --- | --- | --- |
| M2 | -0.000057 | 0.0172 | 0.0161 | -0.000242 | +0.000138 |
| M3 | -0.000390 | 0.0070 | 0.0090 | -0.000845 | +0.000043 |
| M3 symmetric | -0.000089 | 0.0165 | 0.0109 | -0.000556 | +0.000391 |
| E1 | -0.004760 | 0.0395 | 0.0128 | -0.008069 | -0.001186 |
| E2 | -0.000712 | 0.0194 | 0.0226 | -0.001788 | +0.000500 |
| E3 | -0.005039 | 0.0376 | 0.0070 | -0.008279 | -0.001435 |
| E4 | -0.001717 | 0.0243 | 0.0277 | -0.003338 | +0.000000 |

All seven observed held-out NLLs decline; only E1 and E3 calibration-specific loss intervals exclude zero. E2, E4 and ordinary M3 ECE increase; M2 Brier increases slightly. Positive scalar scaling preserves rankings and therefore hard-label accuracy and macro F1. NLL strongly penalizes low probability of the observed class, Brier weights all squared probability errors, and ECE depends on binning and sample size. Optimizing NLL need not improve all these metrics. M1 has extremely small confidence ECE because the test majority frequency matches the train prior; individual predictions are still constant. Calibration should be interpreted alongside discrimination and probability scoring.

![Figure 15](figures/final_evaluation/ece.png) ![Figure 15](figures/final_evaluation/brier.png)

*Figure 15. Held-out confidence ECE and multiclass Brier scores.*

## 18. Computational efficiency and deployment benchmarks

Development batch-8 GPU inference medians 32.28 ms E1, 65.04 E2, 32.36 E3, 64.97 E4 include padding, transfers and synchronized softmax but exclude tokenization. Local CPU M3 9.69 ms and M3 symmetric 14.74 ms include feature extraction. Separate hardware and boundaries limit comparisons. Held-out V100 inference allocated 178 seconds (0.0494 GPU-hours), Python invocation 166.42 seconds; calibrated scalar overhead measured separately on CPU, with no calibrated end-to-end GPU latency claim.

**Table 15. Local CPU direct engine synthetic benchmark, median ms.**

| Mode | 68 chars | 4,336 chars | 51,925 chars | Peak MiB |
| --- | --- | --- | --- | --- |
| lightweight | 10.73 | 12.22 | 34.42 | 317.4 |
| contextual | 206.24 | 1477.42 | 1699.47 | 1194.0 |

Two CPU threads, three warmups and ten timed synthetic requests per size include preparation, symmetric inference and calibration. Contextual medium/long inputs truncate to 512 tokens. Lightweight uses full text. Separate fresh processes measured first prediction 937.93 ms lightweight and 7,057.75 ms contextual. RSS is sampled process memory. The local machine has 15.73 GiB RAM and 8 logical CPU threads.

**Table 16. Second fresh local HTTP smoke run, synthetic short input.**

| Mode | Cold ms | Warm median | Warm P95 |
| --- | --- | --- | --- |
| lightweight | 642.22 | 24.57 | 32.09 |
| contextual | 7951.14 | 221.31 | 236.38 |

Five sequential warm calls per mode timed loopback HTTP request/response excluding client construction. Cold includes lazy model load. First-run cold 965.54/13,861.73 ms; warm medians 29.41/242.98 ms. Second-run three mixed concurrent requests succeeded in 0.951 seconds. Health cache transitioned from empty to M3 and augmented transformer. This demonstrates bounded local feasibility; production throughput remains unmeasured.

## 19. Reusable inference and interactive application

PreferenceRankEngine validates aligned single-turn text or multi-turn arrays, 128 turns and 100,000 total characters. Frozen checksum-verified artifacts load lazily and cache; the model-specific adapters reuse classical features and balanced transformer formatting. Responses return class order, probabilities, confidence, entropy, exact maximum ambiguity, paired probabilities, TV, latency and truncation. Lightweight defaults to calibrated symmetric M3; contextual to calibrated E4. FastAPI wraps the shared engine with synchronous CPU-bound handlers, a lock and one worker. A 2 MiB request body limit, typed validation and sanitized errors protect local use. HTTP 422 denotes invalid input, 413 oversized body, 503 unavailable artifacts and 500 internal failure.

Endpoints /health, /models, /predict, /compare and /research/results expose typed predictions and aggregate reports. Gradio uses only the loopback API. Its four tabs provide preference evaluation, bias analysis, comparison and research results, with advanced model choices. Windows PowerShell launcher starts both local services, waits for readiness and cleans up on interruption. Public sharing and telemetry are disabled; text is transient. The system has no production service load test or authentication.

![Figure 16](figures/application/preference-original.png) ![Figure 16](figures/application/preference-swapped.png)

*Figure 16. Actual Chrome preference tab using a synthetic gravity comparison, before and after swapping and reevaluating.*

![Figure 17](figures/application/bias-analysis.png) ![Figure 17](figures/application/model-comparison.png)

*Figure 17. Actual bias visualization and primary-mode comparison cards from Chrome.*

## 20. Application testing and scientific demonstration

Initial 69 tests missed the stale prediction card. In Chrome, swapping exchanged the texts but left the original card. The click binding omitted the prediction HTML component and bypassed the evaluation queue. The repair reverses the input strings and empties the card, with evaluate/swap/clear sharing a concurrency group. Regression tests check rendered event configuration, distinct/empty text, double swap, Unicode and multiline whitespace. Browser QA exercised all four tabs, repeated evaluations, long truncation, invalid JSON, examples, advanced and duplicate model choices, research refresh and plots. The user manually confirmed that the repaired button worked in the report request.

**Table 17. Actual synthetic paired HTTP predictions on the repaired instance.**

| Mode | Orientation | P(A) | P(B) | P(tie) | Preference |
| --- | --- | --- | --- | --- | --- |
| lightweight | original | 0.404301403 | 0.347559084 | 0.248139513 | A wins |
| lightweight | swapped | 0.347559084 | 0.404301403 | 0.248139513 | B wins |
| contextual | original | 0.323842443 | 0.323610700 | 0.352546857 | Tie |
| contextual | swapped | 0.323610700 | 0.323842443 | 0.352546857 | Tie |

Mapped TV was exactly zero in both modes. Contextual Tie remains the largest class even though A/B exchange. All 71 unit tests passed (69 prior and two added regression tests). Browser console showed non-blocking manifest HTTP 404; manual edits can retain previous card until evaluation. The application QA report documents these limitations and verifies frozen integrity. No new held-out records were accessed for QA or this report.

![Figure 18](figures/application/research-results.png) ![Figure 18](figures/application/research-figures.png)

*Figure 18. Actual research tables and approved aggregate plots. Split labels are explicit.*

![Figure 19](figures/application/contextual-swapped.png)

*Figure 19. Actual contextual swapped prediction demonstrating invariant tie probability.*

## 21. Discussion, threats to validity and future work

The classical model achieved stronger overall predictive performance within this investigation. Full-text sparse inputs, strong regularization and explicit length/similarity cues plausibly contribute. Development M3 improves over M2 and retains its lead on held-out in the calibrated symmetric comparison. The individual numerical feature effects and causal model differences remain untested. The transformer demonstrates contextual capacity and better tie recall but has truncation and compute-constrained training. The small-subset memorization test rules out a complete failure to learn, while the implementation audit supports correct initialization and optimization. Epoch-budget comparison is confounded by hardware/software. These observations do not identify optimal neural training settings.

The matched E1/E3 experiment provides stronger evidence about augmentation at this fixed budget. Held-out intervals support lower loss and TV, with increased directional A effect. Symmetric averaging imposes a stronger algebraic property, preserves it under scaling and increases inference cost. It may conceal rather than remove underlying learned biases. Temperature scaling optimizes one probability objective on a reserved split and can move other calibration measures adversely. Individual preference predictions remain uncertain, with the best observed accuracy below 50%.

### Limitations

One training seed limits optimization-variance inference. Grouping exact normalized prompts cannot remove all semantic leakage. Model identities are excluded as metadata, though text may reveal identity. Arena votes vary by annotator, language, context and time; annotator reliability is unmeasured. The competition dataset is a specific sample. Verbosity and directional-position contrasts are observational, without controlled causal length or user-demographic interventions. Bootstrap intervals capture evaluation-sample uncertainty and are unadjusted for multiple contrasts. Calibration can drift beyond the reserve; confidence binning and sample size limit ECE. Truncation may omit relevant content. CPU benchmarks use one machine and bounded synthetic requests. The local interface has no production load test.

### Future work

Future studies can predeclare multi-seed matched runs, isolate numerical feature groups, extend the C grid below 0.1, and compare longer context or parameter-efficient fine-tuning such as LoRA. Near-duplicate semantic grouping and independent out-of-domain evaluation could test generalization. Controlled length interventions could address causal verbosity questions. Calibration under distribution shift and production service capacity warrant separate protocols. These are proposed studies, not performed experiments.

### Conclusion

PreferenceRank delivers a reproducible three-class preference predictor, a controlled comparison of response-order interventions, independently calibrated probabilities and a verified local CPU application. The sparse classical lead, directional-position tradeoff, and mixed calibration findings demonstrate the importance of empirical evaluation alongside mathematical guarantees. The fixed held-out conclusions are conditional on the sampled comparisons and trained checkpoints.

## 22. Reproducibility appendix

The project root contains AGENTS.md, PROJECT_LOG.md and README.md. Original Kaggle data belongs under data/raw/train.csv; preprocessed and split data, manifests, private prediction caches and model weights are ignored. Preserve the existing research artifacts. The following commands are historical reproduction entry points, to be run only in an authorized reproduction workspace with the appropriate data and checkpoint artifacts. There is no need to repeat held-out inference to regenerate this report.

**Table 18. Reproduction stages and primary files.**

| Stage | Entry point |
| --- | --- |
| Preprocess | src.preprocessing |
| Split | src.split_dataset |
| Classical | src.train_baseline |
| Token audit | src.analyze_transformer_data |
| One epoch | src.train_transformer |
| Two epoch | src.train_transformer_two_epoch |
| Augmentation | src.train_augmented |
| Paired inference | src.paired_inference |
| Calibration | src.fit_calibration |
| Frozen evaluation | src.run_final_evaluation |
| Application | scripts/start_application.ps1 |

Pinned configs include standard_a100.json, two_epoch_v100.json, augmented_v100.json, calibration_v1.json and temperatures_v1.json. Fixed seeds are 42 for split/training, 20261219 for augmentation, and 271828 for the paired group bootstrap (2,000 draws). The prior full EDA used Python 3.11.9; classical environment scikit-learn 1.8.0, NumPy 2.4.6 and SciPy 1.17.1. GPU main environment versions are stated in the training section. Local deployment uses torch 2.7.1 CPU, Transformers 4.57.3, NumPy 1.26.4, SciPy 1.15.3 and isolated sklearn 1.8.0. Application pins Gradio 5.49.1, FastAPI 0.116.1, Uvicorn 0.35.0, HTTPX 0.28.1 and Pydantic 2.11.7.

Aggregate source files: baseline_metrics.json, transformer_data_stats.json, gpu_benchmark.json, transformer_baseline_metrics.json, transformer_diagnostic_metrics.json, transformer_two_epoch_metrics.json, bias_metrics.json, calibration_metrics.json, final_evaluation_metrics.json, deployment_benchmark.json and application_metrics.json. See reports/final_evaluation_protocol.md for the frozen procedure and reports/report_verification.md for numerical/citation verification. The app startup command is powershell -ExecutionPolicy Bypass -File scripts/start_application.ps1. Open http://127.0.0.1:7860; Ctrl+C stops services. Run python -B -m unittest discover -s tests using the documented application dependency paths. The synthetic smoke command is python -B -m src.application.smoke --output models/application/repeated_smoke.json. See application_summary.md for setup and exact prerequisites.

## References

[1] Chiang, Wei-Lin; Zheng, Lianmin; Sheng, Ying; Angelopoulos, Anastasios Nikolas; Li, Tianle; Li, Dacheng; Zhu, Banghua; Zhang, Hao; Jordan, Michael; Gonzalez, Joseph E.; Stoica, Ion. Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference. Proceedings of the 41st International Conference on Machine Learning, PMLR 235, 8359–8388, 2024. [https://proceedings.mlr.press/v235/chiang24b.html](https://proceedings.mlr.press/v235/chiang24b.html)

[2] Zheng, Lianmin; Chiang, Wei-Lin; Sheng, Ying; Zhuang, Siyuan; Wu, Zhanghao; Zhuang, Yonghao; Lin, Zi; Li, Zhuohan; Li, Dacheng; Xing, Eric P.; Zhang, Hao; Gonzalez, Joseph E.; Stoica, Ion. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. Advances in Neural Information Processing Systems 36, Datasets and Benchmarks Track, 2023. [https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html)

[3] Salton, Gerard; Buckley, Christopher. Term-weighting approaches in automatic text retrieval. Information Processing & Management 24(5), 513–523, 1988. [https://doi.org/10.1016/0306-4573(88)90021-0](https://doi.org/10.1016/0306-4573(88)90021-0)

[4] Vaswani, Ashish; Shazeer, Noam; Parmar, Niki; Uszkoreit, Jakob; Jones, Llion; Gomez, Aidan N.; Kaiser, Lukasz; Polosukhin, Illia. Attention Is All You Need. Advances in Neural Information Processing Systems 30, 2017. [https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)

[5] Devlin, Jacob; Chang, Ming-Wei; Lee, Kenton; Toutanova, Kristina. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. Proceedings of NAACL-HLT, 4171–4186, 2019. [https://aclanthology.org/N19-1423/](https://aclanthology.org/N19-1423/)

[6] He, Pengcheng; Liu, Xiaodong; Gao, Jianfeng; Chen, Weizhu. DeBERTa: Decoding-enhanced BERT with Disentangled Attention. International Conference on Learning Representations, 2021. [https://arxiv.org/abs/2006.03654](https://arxiv.org/abs/2006.03654)

[7] He, Pengcheng; Gao, Jianfeng; Chen, Weizhu. DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. International Conference on Learning Representations, 2023. [https://arxiv.org/abs/2111.09543](https://arxiv.org/abs/2111.09543)

[8] Guo, Chuan; Pleiss, Geoff; Sun, Yu; Weinberger, Kilian Q.. On Calibration of Modern Neural Networks. Proceedings of the 34th International Conference on Machine Learning, PMLR 70, 1321–1330, 2017. [https://proceedings.mlr.press/v70/guo17a.html](https://proceedings.mlr.press/v70/guo17a.html)

[9] Efron, Bradley; Tibshirani, Robert J.. An Introduction to the Bootstrap. Chapman & Hall/CRC, 1993. [https://dblp.dagstuhl.de/rec/books/sp/EfronT93.html](https://dblp.dagstuhl.de/rec/books/sp/EfronT93.html)

[10] LMSYS. LMSYS - Chatbot Arena Human Preference Predictions. Kaggle competition dataset, 2024. [https://www.kaggle.com/competitions/lmsys-chatbot-arena/data](https://www.kaggle.com/competitions/lmsys-chatbot-arena/data)
