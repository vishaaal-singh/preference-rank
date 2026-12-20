# PreferenceRank project instructions

PreferenceRank predicts human preferences between two LLM responses to the same prompt. Its outputs are probabilities for A wins, B wins, and tie. The student knows Python and basic classical ML and is learning advanced deep learning.

- Work in small, manageable milestones and prioritize learning over implementation speed. Explain important choices and the mathematical intuition behind them.
- Implement only the approved milestone. Day 1 Phase 1 covers environment setup and dataset access checks. EDA and training require approval.
- Prevent leakage and make experiments reproducible. Record split rules, seeds, dependency versions, and evaluation settings when applicable.
- Use the prompt and both responses as predictive inputs. Exclude model identities from predictive features.
- Report only observed experimental results. Maintain `PROJECT_LOG.md` with actual progress, decisions, errors, and results.
- Never commit raw data, credentials, or large model checkpoints.
- Develop on local CPU initially and prepare for Kaggle GPU training when the approved milestone calls for it.

## Roadmap

1. Environment setup and EDA.
2. Preprocessing, leakage-aware splitting, and a TF-IDF and logistic regression baseline.
3. Transformer fundamentals and tokenization.
4. DeBERTa fine-tuning across Days 4 and 5.
5. Day 6 model evaluation and bias analysis.
6. Day 7 response-swap augmentation and symmetric inference.
7. Day 8 probability calibration and ablation studies.
8. Day 9 Gradio and FastAPI deployment.
9. Day 10 documentation and interview preparation.

LoRA fine-tuning is optional and requires approval.
