# PreferenceRank reusable inference engine

Both primary modes and the frozen M2/M3/E1?E4 research configurations are available through src.inference.PreferenceRankEngine. Lightweight defaults to calibrated symmetric M3; contextual uses calibrated symmetric E4, as specified before deployment. Models load lazily, cache by underlying checkpoint, and reuse features/tokenization and frozen probability calibration.

## Artifacts and environment

Both transformer checkpoints were transferred from the existing authorized PADUM scratch directory into ignored models/deployment/standard and models/deployment/augmented directories. Each weight file is 567,601,628 bytes, matches its frozen SHA-256 and reproduces its saved model-state hash. The transferred final configuration hash matches PADUM for both checkpoints. The pinned original tokenizer and classical artifact hashes match the frozen records. Source, calibration configuration and temperature hashes were verified.
The local machine has 15.73 GiB RAM, four physical/eight logical CPU cores and no CUDA device. Local deployment uses Python 3.11.9, torch 2.7.1 CPU, Transformers 4.57.3, NumPy 1.26.4, SciPy 1.15.3 and scikit-learn 1.8.0. An isolated ignored dependency target supplies sklearn 1.8.0 without altering the existing transformer/classical environments. The CPU transformer uses FP32; the remote research model used FP16 and a different Transformers version.

## Input and output

A request accepts text or aligned lists of turns, preserving Unicode, code and whitespace in nonblank turns. Null responses and blank turns use the original frozen markers and response-length counting policy. Empty conversations, null prompts, wholly blank prompts, mismatched turn counts and non-string/non-null response turns raise validation errors. Application limits are 128 turns and 100,000 total characters per comparison; larger requests are rejected explicitly. Contextual inference uses exactly the frozen balanced 512-token formatting with dynamic padding and reports original/retained content-token counts, encoded length and dropped turns. Lightweight processes full text.
The typed PredictionResult returns ordered A/B/tie probabilities, maximum probability, entropy, calibration/symmetry status, applied temperature (null when disabled), requested raw orientation probabilities, raw and final TV discrepancy, truncation metadata and elapsed wall milliseconds. Ordinary mode computes the other orientation only when include_pair=True. Exact A/B maximum ties return A/B ambiguous and a list of maximal classes. Predictions estimate preferences, with no factual correctness judgment.

## Local CPU benchmark

Synthetic cases contain 68, 4,336 and 51,925 characters. Fresh process per mode; two CPU threads, three warmups, ten alternating timed single-comparison predictions per ordinary/symmetric case. End-to-end latency includes input handling, preprocessing, model execution and calibration. Peak resident memory sampled every 15 ms.

| Mode | Model load (s) | First prediction (ms) | RSS before (MiB) | RSS after first prediction (MiB) | Sampled peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| lightweight | 0.29 | 937.9 | 284.1 | 315.1 | 317.4 |
| contextual | 6.82 | 7057.8 | 283.1 | 999.2 | 1194.0 |

| Mode | Input | Ordinary median ms | Symmetric median ms | Symmetric P95 ms | Measured overhead |
|---|---|---:|---:|---:|---:|
| lightweight | short | 7.93 | 10.73 | 15.96 | 1.35x |
| lightweight | medium | 8.38 | 12.22 | 16.42 | 1.46x |
| lightweight | long | 19.95 | 34.42 | 34.74 | 1.73x |
| contextual | short | 151.13 | 206.24 | 254.76 | 1.36x |
| contextual | medium | 832.32 | 1477.42 | 1641.82 | 1.78x |
| contextual | long | 923.43 | 1699.47 | 1851.94 | 1.84x |

The medium and long contextual inputs were trimmed to 512 tokens from 756 and 9,464 tokens respectively; original/retained token counts are in the benchmark JSON. Contextual inference fits the available local memory for a single process. These are measured local CPU timings, not earlier PADUM GPU batch results.

## Verification and limitations

All 59 tests passed, including ten new inference tests. Tests check synthetic validity/Unicode/code/markers, long balanced truncation, missing or corrupt artifacts, exact ties, lazy loading, repeated predictions, symmetric equivariance and JSON serialization. One development comparison per transformer checkpoint matched the frozen CPU inference pipeline within 1e-6 and the existing GPU predictions within 0.005 absolute probability tolerance. Classical adapter matched frozen classical feature inference within 1e-12. The full test dataset was not read during this milestone.

No model fitting, temperature refitting, additional held-out evaluation or application integration was performed. The current benchmark does not establish behavior under concurrent service requests. The engine serializes inference requests on each instance and keeps loaded artifacts in memory.

## Reproduction

Use the existing transformer environment with an isolated exact sklearn dependency target on Windows PowerShell. The original environments remain unchanged.

~~~powershell
.venv-transformer/Scripts/python.exe -m pip install --target models/deployment/python-deps --no-deps scikit-learn==1.8.0
$env:PYTHONPATH = "$PWD/models/deployment/python-deps"
.venv-transformer/Scripts/python.exe -B -m src.inference --device cpu --mode lightweight --include-pair
.venv-transformer/Scripts/python.exe -B -m src.inference --device cpu --mode contextual --include-pair
.venv-transformer/Scripts/python.exe -B -m unittest discover -s tests
.venv-transformer/Scripts/python.exe -B -m src.benchmark_inference --mode lightweight --output models/deployment/lightweight_benchmark_final.json
.venv-transformer/Scripts/python.exe -B -m src.benchmark_inference --mode contextual --output models/deployment/contextual_benchmark.json
~~~

Place the original frozen classical joblib artifacts in models/baseline and the original pinned tokenizer files and manifest in models/deberta-v3-small. Retrieve the saved final model.safetensors and config.json for each transformer from its authorized PADUM final directory using SCP, into models/deployment/standard and models/deployment/augmented. The engine verifies the exact frozen weight/tokenizer/config hashes before loading. No model weights or raw datasets belong in Git. The lightweight-only CLI also works in the original classical environment with --device cpu.

Python API:

~~~python
from src.inference import PreferenceRankEngine
engine = PreferenceRankEngine(device='cpu')
result = engine.predict('Explain gravity', 'Mass attracts mass.', 'Gravity is light.', mode='lightweight', include_pair=True)
print(result.to_dict())
~~~

Modes lightweight/contextual default to calibration and symmetric inference. For a research configuration pass mode='M2', 'M3', 'M3 symmetric', 'E1', 'E2', 'E3' or 'E4'; calibrated=False returns the corresponding frozen uncalibrated variant. device='auto' selects CUDA when available, otherwise CPU; device='cuda' fails explicitly if unavailable. Classical inference always uses CPU.

Await application integration approval.
