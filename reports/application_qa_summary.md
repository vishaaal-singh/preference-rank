# Application QA and swap interaction repair

December 20, 2026. Used only synthetic comparisons through the existing CPU application. No held-out rows, model training, temperature fitting or frozen research artifact modifications.

## Reproduction and diagnosis

On the original live Gradio application, entered the prompt ?Explain gravity in one sentence.? with A ?Gravity attracts objects with mass.?, B ?Gravity is a type of light.? and evaluated lightweight mode. Clicking Swap responses visibly exchanged the textboxes, yet the old A-wins result (40.43% A, 34.76% B, 24.81% tie) remained visible with the opposite input orientation. The previously reported complete failure to exchange text was not reproduced. The observed stale-output defect was reproduced.

The original click binding returned `(b, a)` to `[a, b]`, leaving the HTML prediction component outside the output list. The callback input and output component references and order were correct for text swapping; omission of the card explains the misleading visible result. Because the original swap used `queue=False`, it could also race a queued evaluation; this risk was identified by code inspection, not independently reproduced as a race. No inference engine defect was implicated. A duplicate launcher attempt was rejected by the occupied default backend port, so the repaired instance was tested on API 8001 and UI 7861 while the user's existing instance was left intact.

## Implementation

`swap_responses` returns the two incoming strings in reverse order plus an empty result card. The rendered click event binds only Response A and Response B as inputs and those same textboxes plus the prediction card as outputs. It makes no inference API call and preserves all unrelated settings. Evaluate, Swap responses and Clear share the preference concurrency group, so a pending evaluation finishes before a queued swap clears its result. A swap request is accepted again once the previous click completes, avoiding concurrent stale text snapshots. The UI remains responsive while idle. Existing model inference code is unchanged.

## Browser QA

| Area | Actual Chrome result |
|---|---|
| Preference evaluation | Original and swapped predictions observed for M3 symmetric and E4; swap visibly exchanged both fields and removed the old prediction card; prompt, selected model and calibration remained intact. Repeated evaluations and double swap were observed. |
| Text edge cases | Unicode and multiline text moved to an empty counterpart and back. Browser accessibility text normalizes displayed whitespace; exact Unicode, indentation and whitespace were separately checked by regression test. Clear removed all three inputs and reset model/settings/output. |
| Validation and examples | Clear, empty evaluation alert, malformed multi-turn JSON message, and gravity example selection observed. Long contextual input resulted in 512/512 tokens, content counts [6, 780, 7], retained [6, 484, 7], zero dropped turns. |
| Bias analysis | Raw original percentages 47.22/32.45/20.33; raw swapped 36.99/32.96/30.05; class-remapped 32.96/36.99/30.05. Raw TV 0.142622, final TV 0.000000. Both calibrated and uncalibrated labels observed after toggling. |
| Model comparison | Lightweight versus contextual cards displayed; advanced selector changed first configuration to ordinary M3; repeated comparison returned M3 and E4. Duplicate M3 selection returned an explicit distinct-model validation error and cleared the second card. |
| Research results | Held-out, development, calibration, bootstrap intervals, verbosity, CPU metrics and limitations visible. Refresh clicked; all three aggregate figures rendered (held-out loss, development TV and reliability). Tables scroll horizontally/vertically when needed. |
| Tab state | Preference input and its long-context prediction remained intact after visiting other tabs. Bias and comparison tabs started with independent fields. Manual edits outside the swap/clear actions can still leave the previous card until evaluation; further general input-change invalidation is a potential usability improvement. |

Chrome console inspection showed HTTP 404 for Gradio's web app manifest (`manifest.json`), a non-blocking frontend issue. No swap-related JavaScript error was identified in the inspected console view. The repaired launcher terminal showed successful startup and no inference traceback during the checks. Full console history and all possible viewport sizes were not exhaustively inspected. At 75% zoom the tables and probability plots were readable with scrolling; screenshots capture the relevant result sections, and some page content extends beyond the viewport.

## Scientific verification

The actual rendered browser cards displayed the following rounded values. A separate live HTTP request for each orientation on the same repaired backend recorded full precision in `application_metrics.json`.

| Mode | Orientation | P(A) | P(B) | P(tie) | Preference | Mapped TV |
|---|---|---:|---:|---:|---|---:|
| Lightweight | Original | 0.4043014030 | 0.3475590843 | 0.2481395127 | A wins | 0 |
| Lightweight | Swapped | 0.3475590843 | 0.4043014030 | 0.2481395127 | B wins | 0 |
| Contextual | Original | 0.3238424431 | 0.3236106999 | 0.3525468570 | Tie | 0 |
| Contextual | Swapped | 0.3236106999 | 0.3238424431 | 0.3525468570 | Tie | 0 |

All mapped probability discrepancies were exactly zero, below the 1e-12 tolerance. The A/B probabilities are unequal in both models; contextual tie is the semantic class with the largest probability. A/B probabilities exchange and the tie probability remains invariant. Raw TV is 0.14262163982831375 for lightweight and 0.23586535453796387 for contextual. This verifies order equivariance on this synthetic example.

## Regression tests

71 tests passed (69 existing plus two regression tests, 14.133 seconds). Tests cover distinct strings, empty sides, double-swap identity, Unicode, multiline code and whitespace, cleared result, and actual Gradio-generated event configuration including input/output component IDs, queue enabled and absence of unrelated output components. The live browser interactions above complement these tests; a separately automated browser runner was not added. Existing tests cover model parity and symmetric inference. Frozen source and configuration hashes verified after the repair.

## Screenshots

Actual Chrome full-screen captures of synthetic inputs and approved aggregate research results; no desktop or browser account chrome included. The images are saved under `reports/figures/application/`.

- [bias-analysis](figures/application/bias-analysis.png)
- [contextual-swapped](figures/application/contextual-swapped.png)
- [model-comparison](figures/application/model-comparison.png)
- [preference-original](figures/application/preference-original.png)
- [preference-swapped](figures/application/preference-swapped.png)
- [research-figures](figures/application/research-figures.png)
- [research-results](figures/application/research-results.png)

The user should verify the repaired button in their own browser session before project closeout. The alternate QA instance remains running locally.
