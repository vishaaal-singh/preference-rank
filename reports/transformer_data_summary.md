# Day 3 — Transformer input preparation and token audit

## Implementation

The verified original training split contained 45,977 comparisons. Development (4,022), calibration (1,724), and test (5,747) retain their existing assignments. The analysis reads only verified training content. Labels remain 0 = A wins, 1 = B wins, 2 = tie.

The pinned model is `microsoft/deberta-v3-small` revision `a36c739020e01763fe789b4b85e2df55d6180012`. The official model card and [revision files](https://huggingface.co/microsoft/deberta-v3-small/tree/a36c739020e01763fe789b4b85e2df55d6180012) identify the original PyTorch weights. The local SHA-256 of the 286,059,269-byte weight file matched the published digest, `d4b0ebcc7799a2c2dde1a39199cb0ed709f2c6b63a48b8c05133b77955f271a9`. The SentencePiece file also matched its published digest. Tensor-only loading and conversion produced `model.safetensors` with SHA-256 `48feac98d6d367dbc5f281b56433a5959cf90a243ecb59cb72884fe73eac0e34`. The offline CPU load instantiated 141,897,219 total and trainable parameters and produced finite three-class logits with an initialized classification head. No optimization was performed in this local smoke test.

The fast tokenizer conversion emitted a byte-fallback warning. The final audit and tests use the original slow `DebertaV2Tokenizer` (SentencePiece), Transformers 4.57.3 and SentencePiece 0.2.1, to preserve the source tokenizer's behavior on unusual characters. The original pinned SentencePiece model was used throughout the final measurements.

## Input format

Each turn consists of one shared user segment followed by aligned candidate A and B segments. The actual tokenized labels are User: [5675, 294], A: [336, 294], B: [736, 294]. They use equal-length A and B prefixes without adding new vocabulary entries. There is a pretrained separator between segments and the standard outer classification and separator tokens. We tokenize content and labels separately, then concatenate the token IDs.

Single turn (synthetic illustration):

~~~text
[CLS] User: What is a prime number? [SEP]
A: An integer greater than one with two positive divisors. [SEP]
B: A number divisible by two. [SEP]
~~~

Multi-turn (synthetic illustration):

~~~text
[CLS] User: Explain recursion. [SEP]
A: A function calls itself. [SEP]
B: It repeats a computation through self-calls. [SEP]
User: Show a base case. [SEP]
A: if n == 0: return 1 [SEP]
B: [MISSING_RESPONSE] [SEP]
~~~

The prompt is present once per turn. Missing and blank placeholders remain content in their original positions. The predictive sequence uses only the message content. Target labels are returned as a separate tensor. Audit fields and model identities are never read by the formatter.

## Balanced truncation algorithm

- Compute the full token length using actual per-segment token IDs. Reserve all role markers, separators and outer special tokens.
- Preserve entire aligned triplets. If the markers and a minimum per role cannot fit, remove the oldest whole triplets. All fully fitting comparisons retain every turn.
- For long inputs, reserve up to approximately one third of available content for prompts, with at least enough room for each retained turn when feasible. Divide the remainder fairly between A and B. A short response releases unused budget to its counterpart. If both responses fit, extra tokens are available to the prompt.
- Within each role, distribute tokens across turns using equal shares and redistribute leftover tokens; indivisible per-turn remainders go to the newest turn. Very long individual messages retain a prefix and suffix with the tokenized `[...]` cue (five tokens, included in budget). Small partial budgets retain a prefix.
- When both responses exceed their equal allocation and one token is left, give it to the prompt if possible. Otherwise leave it unused. This avoids systematic A/B rounding preference.
- Construct attention masks and pad only to the longest encoded item in the batch. The output never exceeds its configured maximum length.

The two response roles share exactly the same allocation and trimming rule. The only role-specific content is their A/B header. On the full training split, swapping responses swapped retained token content at both limits, including identical prompt retention and dropped-turn counts. This audit performs no dataset augmentation. Equal retained token budgets can still yield different retention fractions when the original response lengths differ. Head/tail truncation may lose important middle context, and truncation cannot establish response-order invariance of the transformer itself.

## Measured training-only token lengths

The original prompt and response counts exclude structural token overhead; total includes headers, separators and outer special tokens before truncation.

| Field | Median | P90 | P95 | P99 | Maximum |
|---|---:|---:|---:|---:|---:|
| Prompt | 20 | 165 | 312.2 | 1,082.2 | 6,028 |
| Response A | 226 | 580 | 790 | 1,471 | 11,728 |
| Response B | 230 | 578 | 785 | 1,503.2 | 15,670 |
| Full serialized | 526 | 1,280.4 | 1,760.2 | 3,433.5 | 16,460 |

| Limit | Truncated comparisons | Mean prompt retention | Mean A retention | Mean B retention | Whole-turn drops | Swap-consistent rows |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 76.23% | 90.40% | 57.39% | 57.23% | 3 | 45,977 |
| 512 | 51.15% | 95.65% | 80.42% | 80.42% | 0 | 45,977 |

The average per-comparison A-minus-B retention is +0.166 percentage points at 256 and +0.0064 percentage points at 512. Mean absolute per-comparison retention gaps are 14.57 and 9.39 percentage points. The gap is caused by differing response lengths under balanced allocation. At 512, A and B median retention is 100%, and the tenth-percentile retention is about 36.1% for each. Retention fractions are means over comparisons, with empty original content counted as fully retained. Full token-length distributions and retention bins are in [transformer_data_stats.json](transformer_data_stats.json).

**Recommendation from token measurements:** 512 tokens is the primary candidate. It retains about 23 percentage points more response content and keeps every observed aligned turn. Use 256 only if empirical GPU runtime or memory necessitates a budget adjustment.

[Token lengths](figures/transformer_data/token_lengths.png) · [Retention distributions](figures/transformer_data/token_retention.png)

## Reproduction and tests

Local isolated Python 3.11.9, PyTorch 2.7.1+cpu, Transformers 4.57.3, NumPy 1.26.4, SciPy 1.15.3, scikit-learn 1.6.1 and the pinned dependencies in requirements-transformer.txt. The Day 2 classical environment was maintained separately. Commands executed from the project root:

~~~powershell
python -m venv .venv-transformer
.\.venv-transformer\Scripts\python.exe -m pip install -r requirements-transformer.txt
.\.venv-transformer\Scripts\python.exe -B -m src.stage_deberta
.\.venv-transformer\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv-transformer\Scripts\python.exe -B -m src.analyze_transformer_data
~~~

Install PyTorch 2.7.1 CPU from the official CPU wheel index separately before local reproduction. For the staging command, download config.json, tokenizer_config.json, spm.model and pytorch_model.bin from the revision's resolve endpoint into models/deberta-v3-small. The code verifies hashes before conversion. The first source revision examined did not contain the weight file and returned HTTP 404. The complete official revision above resolved the issue. All 28 tests passed in the isolated environment, including eight new tokenizer tests and 20 existing tests. The original 20 tests were also rerun in the classical environment. The audit regenerated the results from the original training split twice with the slow tokenizer and produced the same statistics. No final test or calibration content was inspected.
