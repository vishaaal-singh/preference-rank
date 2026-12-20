# Kaggle fallback preparation

Use this only after the user approves switching from PADUM. Create a private Kaggle notebook with one CUDA GPU (a T4 candidate if offered). The specific accelerator must be inspected in the session. Retain the original 512-token/microbatch-8/accumulation-2/effective-16/one-epoch configuration. The configuration file's GPU name filter must match the observed accelerator. If memory or software compatibility fails, record it and obtain approval before changing the experiment.

Upload privately only the following files in the same project-relative layout:
- `src/conversations.py`, `src/transformer_data.py`, `src/stage_deberta.py`, `src/gpu_benchmark.py`, `src/train_transformer.py`
- `config/standard.json` and `config/standard_kaggle.json`
- `models/deberta-v3-small/{config.json,tokenizer_config.json,spm.model,model.safetensors,checkpoint_manifest.json}`
- `data/splits/train.jsonl.gz` and `data/splits/development_validation.jsonl.gz`

The checkpoint and split checksums are verified by the trainer. Keep the uploaded data/model artifacts private. The original verified PADUM tokenizer versions were Transformers 4.46.3, SentencePiece 0.2.0, NumPy 1.26.4 and PyTorch 2.3.1+cu121. In the Kaggle notebook inspect Python, torch, CUDA and available GPU with nvidia-smi, and install a compatible isolated version set. Pin the tokenizer to the same versions where available and verify the benchmark sample encoding before training. Save the actual environment versions and retain that environment for the matched augmented run. The notebook working directory must be the project root and writable for checkpoints/cache. Input data can be copied or linked from the private dataset mount.

Run the same training entry point only after the hardware change is approved:

~~~bash
python -B -m src.train_transformer --config config/standard_kaggle.json \
  --checkpoint models/deberta-v3-small \
  --train data/splits/train.jsonl.gz \
  --dev data/splits/development_validation.jsonl.gz \
  --cache /kaggle/working/preference_rank_cache \
  --output /kaggle/working/preference_rank_standard
~~~

The trainer runs its GPU smoke gate before the full epoch. Retain the initial/final safetensors, latest resume checkpoint, metrics JSON and development predictions privately. Do not upload calibration or held-out test data. This fallback has been prepared, with Kaggle availability and compatibility still to be verified.

