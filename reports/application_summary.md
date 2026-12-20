# Local interactive application

Completed December 20, 2026. Both primary modes use the existing frozen inference engine and calibrated symmetric configurations. No models or temperatures were fitted and no held-out records were accessed.

## Architecture and workflow

- `src/application/api.py` wraps the shared lazy engine in FastAPI. GET `/health`, GET `/models`, POST `/predict`, POST `/compare`, and GET `/research/results` expose typed requests and responses. `/docs` provides OpenAPI documentation.
- Single-turn strings and aligned JSON turn arrays reuse the original engine validation. The fixed class order is A wins, B wins, tie. Limits are 128 turns, 100,000 total characters and 2 MiB per HTTP request. Invalid inputs return 422, oversized bodies 413, unavailable artifacts 503 and unexpected inference failures 500 with sanitized errors.
- CPU work runs in synchronous request handlers and is serialized around the shared engine. One backend worker avoids duplicate model allocations. The health endpoint does not load checkpoints.
- `src/application/frontend.py` uses loopback HTTP exclusively. Preference evaluation, bias analysis, model comparison and research results are separate tabs. The advanced comparator accepts named research configurations. All submitted text is transient. Probability bars, entropy, exact maximum ambiguity, calibration, symmetry and contextual truncation information come from engine results. Raw paired probabilities and mapped swap values precede calibration; final symmetric values use the selected calibration stage.
- Research tables and three approved aggregate plots use existing reports only. Symmetric averaging guarantees zero mapped probability discrepancy; this does not establish universal fairness. Human preferences are observational and predictions do not establish factual correctness.
- The PowerShell launcher starts two loopback processes, waits for readiness and shuts down both on interruption. Gradio sharing and analytics are disabled; transformer downloads are offline; request access logging is disabled. The UI queue is limited to 16 pending events with concurrency one; its HTTP timeout is 120 seconds.

## Windows installation and startup

From the project root, with the existing verified `.venv-transformer` and frozen model artifacts available:

```powershell
.\.venv-transformer\Scripts\python.exe -m pip install --target models/deployment/python-deps --no-deps scikit-learn==1.8.0
.\.venv-transformer\Scripts\python.exe -m pip install --target models/application/python-deps -r requirements-application-lock.txt
powershell -ExecutionPolicy Bypass -File scripts/start_application.ps1
```

The first command is required only when the isolated deployment dependency target is absent. The application dependency target preserves the research virtual environments. Direct dependencies include Gradio 5.49.1, FastAPI 0.116.1, Uvicorn 0.35.0, HTTPX 0.28.1 and Pydantic 2.11.7. The complete installed dependency lock is versioned.

Open `http://127.0.0.1:7860` for the interface, or `http://127.0.0.1:8000/docs` for the API. Press Ctrl+C in the launcher terminal to stop both processes. Ports can be changed with `-ApiPort` and `-UiPort`.

Run tests from the project root in a second PowerShell terminal:

```powershell
$env:PYTHONPATH="$PWD/models/application/python-deps;$PWD/models/deployment/python-deps"
$env:GRADIO_ANALYTICS_ENABLED="False"
.\.venv-transformer\Scripts\python.exe -B -m unittest discover -s tests
```

To reproduce the bounded latency smoke test, start a fresh launcher and run before making any predictions:

```powershell
.\.venv-transformer\Scripts\python.exe -B -m src.application.smoke --output models/application/repeated_smoke.json
```

## Measured end-to-end local results

The second fresh-process HTTP run used the same short synthetic gravity example in both modes. Cold includes first model loading, warm uses five sequential requests. Timings cover the HTTP request and response, excluding HTTP client construction. Both runs are recorded in `application_metrics.json`.

| CPU mode | Cold HTTP | Warm median | Warm P95 | Final TV |
|---|---:|---:|---:|---:|
| Lightweight (M3 symmetric) | 642.22 ms | 24.57 ms | 32.09 ms | 0 |
| Contextual (E4) | 7,951.14 ms | 221.31 ms | 236.38 ms | 0 |

First-run cold HTTP timings were 965.54 ms and 13,861.73 ms, respectively. Warm medians were 29.41 ms and 242.98 ms. The synthetic probabilities were identical across runs. Initial health reported zero loaded models; after inference the cache contained M3 and the augmented transformer. Both comparison and research endpoints, OpenAPI and the Gradio home page returned successfully. Three simultaneous mixed requests all succeeded in 0.951 seconds on the second run (0.801 seconds on the first). This is a bounded concurrency check; production-scale throughput is unmeasured.

All four tabs were inspected interactively in Chrome with synthetic input. The preference tab displayed probabilities, the bias tab displayed raw and final discrepancy, the comparison tab returned both models, and the research tab loaded the frozen leaderboard. Screenshots were captured in the interactive session; standalone screenshot files were not saved. The advanced comparison and aggregate figures also have a unit regression test.

## Limitations

The service is a single-machine CPU demonstration with serialized inference, a bounded UI queue, no external authentication or production load testing. Long contextual inputs may be slower and are truncated by the frozen engine. A cold transformer request can take several seconds. Probability calibration and bias results retain the limitations of the frozen reports. No additional research evaluation was performed. The deployment requires the locally staged ignored artifacts; missing artifacts produce explicit errors. No live deployment blocker remains.

## Test and integrity results

All 69 unit tests passed (59 existing plus 10 application tests, 13.407 seconds). Frozen source and temperature/configuration hashes were verified after integration. Git inspection showed only the raw-data placeholder tracked under protected dataset and artifact directories.

## Swap interaction QA follow-up

The stale prediction after response swapping was reproduced in Chrome and repaired. The registered swap event now clears the prediction card and shares the evaluation queue. All 71 tests passed. Both live modes exchanged A/B probabilities with exactly zero mapped TV, and seven browser screenshots were saved in `reports/figures/application/`. See [application QA summary](application_qa_summary.md) for the reproduced failure, full probabilities, browser results and remaining limitations.
