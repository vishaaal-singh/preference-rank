# PreferenceRank · Day 2 Phase 1 preprocessing

The pipeline read **57,477** raw comparisons and wrote **57,470** processed comparisons on 2026-12-12. It removed seven exact copies. The raw CSV SHA-256 matched the Day 1 checksum.

## Cleaning and validation

- The expected nine CSV columns must be present. Each target must contain exactly one active binary indicator. The mapping is A wins = 0, B wins = 1, tie = 2.
- `json.loads` decodes each conversation as a nonempty array. Prompt turns must be strings. Response turns can also be JSON null, which becomes `[MISSING_RESPONSE]`. Unexpected types and unequal turn counts fail the run with the record number and ID. Output replaces the previous file only after processing succeeds.
- Empty and whitespace-only strings become `[BLANK_TURN]` in both prompts and responses. This distinguishes a supplied blank string from a null and leaves the turn in its original position. All nonblank strings are preserved exactly after JSON decoding, including capitalization, punctuation, Markdown, and indentation.
- Each candidate stores an ordered list of user and assistant messages. Roles are separate JSON fields, so text that happens to contain a role name cannot create a message boundary.
- The separate grouping prompt applies Unicode NFC and normalizes line endings within each original turn. It preserves case, indentation, and turn boundaries. The earlier case-folding and whitespace-collapse experiment would also merge potentially distinct prompts containing code. The processed output has 3,118 repeated normalized prompt groups covering 8,854 rows. No split was made.

## Missing and blank turns

All **161** EDA string-array failures contained JSON null response turns. There were 142 multi-turn comparisons, 19 single-turn comparisons, and 70 with nulls in both responses. Their labels were **60 A wins, 51 B wins, and 50 ties**. There were no null prompt turns or alignment failures.

| Field | Fields with null | Null turns | Fields with blank | Blank turns |
|---|---:|---:|---:|---:|
| Prompt | 0 | 0 | 5 | 5 |
| Response A | 111 | 120 | 22 | 31 |
| Response B | 120 | 126 | 24 | 35 |

There were 51 comparisons with a blank turn and three with both a null and a blank. In total 209 input comparisons had either issue.

## Duplicates and targets

The duplicate rule keeps the first row with identical source values across every column except ID, including model metadata, response order, and the vote. A repeated prompt can have different responses or votes and remains a separate observation. One otherwise identical comparison had conflicting votes, and both outcomes were retained.

| Outcome | Input | Removed | Output | Output share |
|---|---:|---:|---:|---:|
| A wins (0) | 20,064 | 1 | 20,063 | 34.91% |
| B wins (1) | 19,652 | 3 | 19,649 | 34.19% |
| Tie (2) | 17,761 | 3 | 17,758 | 30.90% |

## Output and examples

The ignored file `data/processed/comparisons.jsonl.gz` is UTF-8 gzip-compressed JSON Lines, one comparison per line. Python can stream it with `gzip.open(path, "rt", encoding="utf-8")` and `json.loads(line)`. Use only `features.candidate_a` and `features.candidate_b` as predictive inputs. The integer `target` is a separate field. The `audit` section holds the source ID, model identities, grouping prompt, and zero-based null and blank turn indices.

These synthetic examples illustrate the actual output format without sharing raw dataset text.

~~~json
[{"role":"user","content":"Show a function."},{"role":"assistant","content":"def f():\n    return 1"}]
~~~

~~~json
[
  {"role":"user","content":"Explain the example."},
  {"role":"assistant","content":"It returns **1**."},
  {"role":"user","content":"And if I change the constant?"},
  {"role":"assistant","content":"[MISSING_RESPONSE]"},
  {"role":"user","content":"Can you clarify?"},
  {"role":"assistant","content":"[BLANK_TURN]"}
]
~~~

## Execution and verification

From the PreferenceRank root in PowerShell:

~~~powershell
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

Seven unit tests passed, covering JSON parsing, null and blank turns, formatting, label mapping, deduplication with conflicting votes, normalization, and schema failure. A separate full-file read checked the output count, labels, alternating roles, alignment, and feature keys for all 57,470 records. Git ignores both the raw CSV and generated dataset.

## Remaining limitations

Normalization does not catch paraphrases or case and whitespace variants. Raw-field deduplication can miss comparisons serialized differently or presented with swapped candidates. Marker strings can also occur literally in raw text, and the audit indices identify which positions were replaced. Future evaluation should check whether the model relies on missingness and whether response text itself reveals model names. No split, TF-IDF fitting, augmentation, or model training was performed.
