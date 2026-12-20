# PreferenceRank — Bias-Aware LLM Evaluation Engine

**Human preference prediction · response-order robustness · probability calibration**

PreferenceRank estimates how people might judge two LLM-generated responses to the same prompt. Given a single-turn or aligned multi-turn comparison, the engine returns three probabilities: **A wins, B wins, tie**. The project studies whether swapping the candidates changes those probabilities, and how augmentation, symmetric inference and calibration affect model performance.

The predicted distribution estimates observed human preferences. It does not establish factual correctness, universal fairness, or objective response quality. Model identities are excluded from predictive features.

[Research report (PDF)](reports/final_report.pdf) · [Methodology and results](#methodology) · [Try locally](#quick-start) · [Application QA](reports/application_qa_summary.md)

## Results at a glance

| Achievement | Verified result |
|---|---:|
| Deduplicated human preference comparisons | 57,470 |
| Independent held-out test comparisons | 5,747 |
| DeBERTa-v3-small full fine-tuning | 141.9M trainable parameters |
| Frozen evaluated configurations / variants | 9 / 16 |
| Best held-out log loss, calibrated M3 symmetric | **1.028018** |
| Relative log-loss reduction vs uniform, calibrated M3 symmetric | 6.43% |
| Best transformer held-out log loss, calibrated E4 | **1.039095** |
| Mean TV reduction, E3 vs E1 ordinary (held-out) | 10.76% |
| Probability-level response-order discrepancy, symmetric modes | Exactly 0 |
| Relative ECE reduction, calibrated vs uncalibrated E3 (held-out) | 81.34% |
| Median warm HTTP, short synthetic input, lightweight / contextual | 24.57 / 221.31 ms |
| Automated unit tests | 71 passed |

## Application preview

The local Gradio interface uses a FastAPI service and the same frozen inference engine as the CLI. The lightweight mode uses calibrated symmetric M3. The contextual mode uses calibrated E4.

| Preference evaluation | Response-order bias analysis |
|---|---|
| ![Preference probabilities for a synthetic comparison](reports/figures/application/preference-original.png) | ![Raw and symmetric probability distributions](reports/figures/application/bias-analysis.png) |

| Model comparison | Research results |
|---|---|
| ![Classical and transformer model cards](reports/figures/application/model-comparison.png) | ![Frozen held-out leaderboard](reports/figures/application/research-results.png) |

The interface supports candidate swapping, calibrated and uncalibrated predictions, uncertainty and token-retention information, and frozen aggregate research results. Inputs stay local by default.

## System architecture

### Research pipeline

```mermaid
flowchart TD
    A["Arena CSV: 57,477 rows"] --> B["Validate, preserve turns, deduplicate: 57,470 rows"]
    B --> C["Stratified normalized-prompt groups"]
    C --> TR["Training: 45,977"]
    C --> DV["Development: 4,022"]
    C --> CA["Calibration: 1,724"]
    C --> TE["Held-out: 5,747"]
    TR --> M["TF-IDF + logistic regression"]
    TR --> E["DeBERTa: standard and swap-augmented"]
    M --> D["Development model comparison"]
    E --> D
    DV --> D
    D --> T["Freeze configurations and checkpoints"]
    CA --> K["Fit scalar temperatures"]
    T --> K
    K --> F["Frozen evaluation and paired bootstrap"]
    TE --> F
```

### Local inference service

```mermaid
flowchart LR
    UI["Gradio frontend"] -->|Loopback HTTP| API["FastAPI + Pydantic"]
    API --> EN["PreferenceRankEngine"]
    EN --> LR["Classical adapter: M2 / M3"]
    EN --> TF["DeBERTa adapter: standard / augmented"]
    LR --> PC["Symmetric averaging + frozen calibration"]
    TF --> PC
    PC --> OUT["A / B / tie, entropy, TV, truncation"]
    OUT --> UI
    API --> R["Approved aggregate research reports"]
```

### Symmetric inference

```mermaid
flowchart TD
    X["Prompt, response A, response B"] --> OR["Original orientation"]
    X --> SW["Swap response A and B"]
    OR --> P["Predict pA, pB, pTie"]
    SW --> Q["Predict qA, qB, qTie"]
    Q --> REM["Class remap: qB, qA, qTie"]
    P --> AVG["Average probability vectors"]
    REM --> AVG
    AVG --> TEMP["Apply frozen temperature"]
    TEMP --> RESULT["Equivariant final probabilities"]
```

## Methodology

- **Leakage-aware grouping.** Validate JSON conversation arrays, preserve aligned turns and separate audit metadata. Remove seven exact duplicates while retaining conflicting votes. Group normalized prompts using deterministic stratified group folds (seed 42); verify zero overlap of source IDs, groups and swap-invariant comparison fingerprints. Semantic paraphrase leakage remains possible.
- **Classical features.** M2 uses a 20,000-term shared TF-IDF vocabulary, prompt and response blocks and signed A−B contrast. M3 adds eight standardized length, cosine similarity and turn-count features. Both select L2 regularization `C=0.1` on development data, at the lower boundary of the tested range.
- **DeBERTa cross-encoder.** Full fine-tuning of the pinned `microsoft/deberta-v3-small` revision uses the jointly encoded prompt and responses, AdamW, FP16, 512 tokens, microbatch 8, accumulation 2, effective batch 16, and seed 42. At 512 tokens the training audit retained 80.42% of candidate content on average, with no whole-turn drops and exact swap-consistent retention across 45,977 training examples.
- **Swap augmentation.** E3 replaces each training exposure with a swapped orientation with probability 0.5, remapping class A↔B and preserving tie. E1 and E3 use the same seed, initialization, 91,954 exposures, 5,748 optimizer updates and V100 software/hardware family. E2 and E4 apply symmetric inference to the respective checkpoints.
- **Symmetric inference.** Average the prediction for the original orientation with the class-remapped prediction for the swapped orientation. Swapping inputs exchanges the final A/B probabilities and preserves tie by construction; exact A/B maximum ties require separate hard-decision handling.
- **Calibration.** Fit one positive scalar temperature per eligible configuration using 1,724 reserved calibration comparisons, minimizing multiclass log loss. Calibrate after averaging in symmetric configurations, preserving probability-level equivariance.
- **Uncertainty.** Run 2,000 paired normalized-prompt-group bootstrap replicates (seed 271828), reporting percentile 95% confidence intervals of per-row loss and TV differences. These intervals measure evaluation-sample variability conditional on the frozen models.

## Experimental results

### Controlled E1–E4 development comparison

All rows are uncalibrated and use the same 4,022 development comparisons. Models E1/E2 share standard weights; E3/E4 share augmented weights.

| Model | Augmented training | Symmetric inference | Log loss ↓ | Accuracy | Macro F1 | Swap consistency | Mean TV ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| E1 | No | No | 1.065031 | 43.19% | 0.4289 | 56.81% | 0.103768 |
| E2 | No | Yes | 1.053433 | 44.88% | 0.4484 | 100.00% | 0.000000 |
| E3 | Yes | No | 1.061125 | 43.71% | 0.4311 | 60.84% | 0.091115 |
| E4 | Yes | Yes | 1.049112 | 45.50% | 0.4550 | 100.00% | 0.000000 |

### Frozen held-out leaderboard

All 16 variants evaluated on the same 5,747 independently reserved test comparisons. Loss is the primary metric. Swap consistency uses the argmax after class remapping; TV is total variation between remapped probability distributions.

| Configuration | Calibrated | Log loss ↓ | Accuracy | Macro F1 | Swap consistency | Mean TV ↓ |
|---|---|---:|---:|---:|---:|---:|
| M3 symmetric | Yes | **1.028018** | 48.03% | 0.4711 | 100.00% | 0.000000 |
| M3 symmetric | No | 1.028107 | 48.03% | 0.4711 | 100.00% | 0.000000 |
| M3 | Yes | 1.036540 | 47.17% | 0.4634 | 70.04% | 0.093152 |
| M3 | No | 1.036930 | 47.17% | 0.4634 | 70.04% | 0.096970 |
| E4 | Yes | **1.039095** | 46.39% | 0.4636 | 100.00% | 0.000000 |
| E4 | No | 1.040812 | 46.39% | 0.4636 | 100.00% | 0.000000 |
| M2 | Yes | 1.041373 | 45.45% | 0.4442 | 65.30% | 0.095778 |
| M2 | No | 1.041430 | 45.45% | 0.4442 | 65.30% | 0.097737 |
| E2 | Yes | 1.042110 | 45.88% | 0.4585 | 100.00% | 0.000000 |
| E2 | No | 1.042822 | 45.88% | 0.4585 | 100.00% | 0.000000 |
| E3 | Yes | 1.044758 | 44.74% | 0.4398 | 60.31% | 0.066537 |
| E3 | No | 1.049797 | 44.74% | 0.4398 | 60.31% | 0.091771 |
| E1 | Yes | 1.050921 | 44.42% | 0.4409 | 57.09% | 0.074540 |
| E1 | No | 1.055682 | 44.42% | 0.4409 | 57.09% | 0.102840 |
| M1 | No | 1.097230 | 34.91% | 0.1725 | 0.00% | 0.007178 |
| M0 | No | 1.098612 | 34.91% | 0.1725 | 100.00% | 0.000000 |

![Held-out log-loss comparison](reports/figures/final_evaluation/log_loss.png)

**Interpretation.** Calibrated symmetric M3 achieved the lowest observed loss overall. Calibrated E4 was the strongest transformer. The paired E4 minus M3 symmetric calibrated loss difference was +0.011077 (95% CI [+0.002863, +0.019310]). The earlier one-epoch transformer also underperformed M3; the diagnostic verified learning capacity and correct initialization, and a two-epoch restart improved development scores. The earlier budget comparison changed both hardware and software, so the causal effect of the extra epoch is unresolved.

Ordinary augmentation (E3−E1) reduced held-out loss by 0.005885 (95% CI [−0.010651, −0.001013]) and mean TV by 0.011069 (95% CI [−0.013964, −0.008327]). The directional A-position contrast nevertheless increased from +0.033173 to +0.050143. The development loss interval included zero. Symmetric averaging guarantees zero mapped probability TV and adds two-orientation inference cost. M3 symmetric calibrated had three exact A/B maximum ties, with 99.95% oriented hard-class agreement.

Temperature scaling reduced observed held-out log loss for all seven eligible configurations. E3 ECE fell from 0.037607 to 0.007018 (81.34% relative reduction), while E2, E4 and ordinary M3 ECE increased. M2 Brier rose slightly. Only E1 and E3 calibration-specific log-loss intervals excluded zero. The human longer-response win rate was 61.59% among 3,929 decisive unequal-length test comparisons. The association is observational.

| Response-order discrepancy (held-out) | Calibration reliability (calibration reserve) |
|---|---|
| ![Mean TV by held-out configuration](reports/figures/final_evaluation/mean_tv.png) | ![Calibration reliability diagrams](reports/figures/calibration/reliability_diagrams.png) |

Full metrics and confidence intervals are available in [held-out evaluation](reports/final_evaluation_summary.md) and [aggregate JSON](reports/final_evaluation_metrics.json).

### Local performance

| CPU mode | Cold HTTP | Warm median HTTP | Warm P95 HTTP |
|---|---:|---:|---:|
| Lightweight | 642.22 ms | 24.57 ms | 32.09 ms |
| Contextual | 7,951.14 ms | 221.31 ms | 236.38 ms |

Second fresh-process run on the documented short synthetic comparison. Cold includes lazy model load. Five warm calls per mode; three mixed concurrent requests succeeded in 0.951 s. See [application benchmark](reports/application_summary.md) and [direct engine benchmark](reports/deployment_benchmark.json). These are local feasibility measurements.

## Technology stack

| Layer | Technologies |
|---|---|
| Data and evaluation | Python, pandas, NumPy, SciPy, scikit-learn, matplotlib |
| Models | TF-IDF, multinomial logistic regression, PyTorch, Hugging Face Transformers, DeBERTa-v3-small, SentencePiece |
| Training infrastructure | PBS, NVIDIA A100 and V100 GPUs, FP16, checkpointed continuation |
| Local serving | FastAPI, Pydantic, Uvicorn, Gradio, HTTPX |
| Reproducibility | Git, SHA-256 manifests, pinned dependency files, unittest, LaTeX |

## Quick start

The demonstrated Windows setup uses Python 3.11. Source, tests, configuration, figures and aggregate results are in Git. **The dataset, trained model weights, private prediction caches and dependency targets are excluded.** A fresh clone can read the reports immediately; actual inference requires the matching artifacts and dependencies.

### 1. Clone the repository

```powershell
git clone https://github.com/vishaaal-singh/preference_rank.git
cd preference_rank
```

### 2. Install dependencies

For data preparation and classical research, create the original separate environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

For the CPU transformer and local application:

```powershell
python -m venv .venv-transformer
.\.venv-transformer\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv-transformer\Scripts\python.exe -m pip install -r requirements-transformer.txt
.\.venv-transformer\Scripts\python.exe -m pip install --target models/deployment/python-deps --no-deps scikit-learn==1.8.0
.\.venv-transformer\Scripts\python.exe -m pip install --target models/application/python-deps -r requirements-application-lock.txt
```

This is the documented local dependency arrangement. Deployment uses the isolated scikit-learn 1.8.0 target to deserialize the frozen classical artifacts; the transformer research environment remains separate. The historical GPU environment uses different package versions listed in the [GPU benchmark](reports/gpu_benchmark.md). The fresh-install commands have not been executed end to end on a second machine.

### 3. Obtain the dataset for research reproduction

Download the competition training CSV after accepting the applicable [Kaggle dataset terms](https://www.kaggle.com/competitions/lmsys-chatbot-arena/data). Place it at `data/raw/train.csv`. The expected source SHA-256 is recorded in [EDA summary](reports/eda_summary.md). Follow the [preprocessing](reports/preprocessing_summary.md) and [splitting](reports/splitting_summary.md) reports for reproduction. Do not use the reserved test records for fitting or model selection. Inference on user-supplied inputs does not need the dataset.

### 4. Prepare or obtain model artifacts

| Mode or component | Required ignored files |
|---|---|
| Lightweight (M3 symmetric) | `models/baseline/m3_classifier.joblib`, `vectorizer.joblib`, `scaler.joblib` in the same directory |
| Optional M2 | `models/baseline/m2_classifier.joblib`, shared `vectorizer.joblib` |
| Contextual (E4) and E3 | `models/deployment/augmented/model.safetensors`, `config.json` |
| Standard E1 and E2 | `models/deployment/standard/model.safetensors`, `config.json` |
| Pinned tokenizer | `models/deberta-v3-small/spm.model`, `tokenizer_config.json`, `config.json`, `checkpoint_manifest.json` |
| Calibration and registry | Versioned `config/temperatures_v1.json`, `config/calibration_v1.json` and frozen source files |

The documented frozen trained artifacts are local/private. Obtain authorized copies from the original research artifact store to reproduce exact inference. A base pretrained checkpoint alone will not reproduce the trained classifiers. [Pinned pretrained revision](https://huggingface.co/microsoft/deberta-v3-small/tree/a36c739020e01763fe789b4b85e2df55d6180012) and `src.stage_deberta` can prepare the original tokenizer/manifest after retrieving the four original source files. See [transformer data preparation](reports/transformer_data_summary.md) and [inference setup](reports/inference_engine_summary.md). The adapters verify exact artifact hashes, class order, checkpoint state and tokenizer hashes. A training reproduction must follow original configurations and frozen protocols; results from retraining may differ. Load joblib files only from a trusted source.

Verify the frozen source/temperature/configuration hashes without reading any dataset:

```powershell
$env:PYTHONPATH = "$PWD/models/application/python-deps;$PWD/models/deployment/python-deps"
.\.venv-transformer\Scripts\python.exe -B -c "from pathlib import Path; from src.inference.registry import frozen_artifacts; frozen_artifacts(Path('.')); print('Frozen integrity verified')"
```

### 5. Run the application

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_application.ps1
```

Open `http://127.0.0.1:7860` for Gradio or `http://127.0.0.1:8000/docs` for FastAPI OpenAPI docs. The launcher binds loopback, starts one CPU backend worker and the frontend, and handles interruption. Press Ctrl+C to stop. Use `-ApiPort 8001 -UiPort 7861` if the defaults are occupied. Missing artifacts produce explicit errors.

### 6. Run automated tests

With the local application dependencies and verified model artifacts available:

```powershell
$env:PYTHONPATH = "$PWD/models/application/python-deps;$PWD/models/deployment/python-deps"
$env:GRADIO_ANALYTICS_ENABLED = "False"
.\.venv-transformer\Scripts\python.exe -B -m unittest discover -s tests
```

The complete 71-test suite includes integration/parity checks that depend on local model artifacts. No held-out dataset is needed for the application smoke test, which uses synthetic input only. For additional setup details and smoke-test commands, see [application summary](reports/application_summary.md).

## Repository structure

```text
preference_rank/
├── config/                     Frozen experiment and temperature configurations
├── data/                       Ignored datasets and split manifests
├── models/                     Ignored checkpoints and dependency targets
├── notebooks/01_eda.ipynb       EDA and aggregate results
├── reports/                    Research reports, metrics, bibliography, PDF/LaTeX
│   └── figures/                Aggregate plots and application screenshots
├── scripts/                    PBS job entry points and local launcher
├── src/                        Data, features, training, metrics and experiment pipelines
│   ├── inference/              Frozen reusable prediction engine
│   └── application/            FastAPI and Gradio integration
├── tests/                      Unit and integration regression tests
├── requirements*.txt          Pinned environment specifications
├── AGENTS.md                   Persistent project instructions
└── PROJECT_LOG.md              Historical execution record
```

## Research documentation

- [Complete technical report (PDF)](reports/final_report.pdf) · [LaTeX source](reports/final_report.tex) · [Markdown source](reports/final_report.md) · [Verification](reports/report_verification.md)
- [Dataset exploration](reports/eda_summary.md) · [Preprocessing](reports/preprocessing_summary.md) · [Leakage-aware splitting](reports/splitting_summary.md)
- [Classical baselines](reports/baseline_summary.md) · [Transformer diagnostic](reports/transformer_diagnostic.md) · [Two-epoch comparison](reports/transformer_two_epoch_summary.md)
- [Response-swap augmentation](reports/augmentation_summary.md) · [Bias evaluation](reports/bias_evaluation.md) · [Ablation study](reports/ablation_summary.md)
- [Calibration](reports/calibration_summary.md) · [Frozen evaluation protocol](reports/final_evaluation_protocol.md) · [Held-out evaluation](reports/final_evaluation_summary.md)
- [Inference engine](reports/inference_engine_summary.md) · [Local application](reports/application_summary.md) · [Application QA](reports/application_qa_summary.md)

## Limitations

- Crowd preferences are subjective and dataset-specific. They do not guarantee correctness or universal fairness. Verbosity associations are observational.
- The matched transformer experiment uses one training seed and a short compute-constrained budget. M3 outperforms the transformer overall in the fixed held-out comparison. The 512-token context may omit important content.
- Exact prompt grouping cannot prevent every form of semantic leakage. Bootstrap intervals do not measure training-seed variance or adjust for all multiple comparisons.
- Symmetric inference requires two orientations and computational overhead; probability equivariance does not remove other biases. Calibration quality can vary across metrics and distribution shifts.
- Local CPU deployment has one worker, serialized inference and bounded concurrency tests. No production throughput or public hosting is claimed. Manual edits may leave the previous prediction card until evaluation; the swap and clear actions invalidate it. Browser QA recorded a non-blocking manifest HTTP 404.

## References and attribution

- Chiang et al. (2024), [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://proceedings.mlr.press/v235/chiang24b.html).
- Zheng et al. (2023), [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html).
- Devlin et al. (2019), [BERT](https://aclanthology.org/N19-1423/); He et al. (2021), [DeBERTa](https://arxiv.org/abs/2006.03654); He et al. (2023), [DeBERTaV3](https://arxiv.org/abs/2111.09543).
- Guo et al. (2017), [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html); Efron and Tibshirani (1993), [An Introduction to the Bootstrap](https://dblp.dagstuhl.de/rec/books/sp/EfronT93.html).
- LMSYS, [Chatbot Arena Human Preference Predictions dataset](https://www.kaggle.com/competitions/lmsys-chatbot-arena/data). See [complete verified bibliography](reports/references.bib).
