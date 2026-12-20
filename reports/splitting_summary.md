# PreferenceRank · Day 2 Phase 2 dataset splitting

The splitter used all **57,470** records from the preprocessed JSON Lines dataset on 2026-12-12. The class mapping remains A wins = 0, B wins = 1, tie = 2.

| Dataset | Rows | Share of input | Unique prompt groups | A wins | B wins | Ties |
|---|---:|---:|---:|---:|---:|---:|
| Input | 57,470 | 100.000% | 51,734 | 20,063 (34.910%) | 19,649 (34.190%) | 17,758 (30.900%) |
| Train | 45,977 | 80.002% | 41,485 | 16,050 (34.909%) | 15,720 (34.191%) | 14,207 (30.900%) |
| Validation | 5,746 | 9.998% | 5,148 | 2,007 (34.929%) | 1,964 (34.180%) | 1,775 (30.891%) |
| Test | 5,747 | 10.000% | 5,101 | 2,006 (34.905%) | 1,965 (34.192%) | 1,776 (30.903%) |

The percentages in the outcome columns use each dataset's own row count. Every split differs from the input by less than 0.02 percentage points for each class.

## Implementation

- `load_comparisons` validates the record structure, integer labels, unique source IDs, canonical audit prompts, and alternating, aligned user/assistant messages. It retains compact metadata for assigning folds.
- `assign_folds` uses scikit-learn 1.8.0 with `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)`. The group ID is SHA-256 of the serialized normalized prompt turns. Stratification seeks similar class proportions while assigning each whole prompt group to one fold. Folds 0–7 are training, fold 8 is validation, and fold 9 is test.
- `comparison_fingerprint` hashes the normalized prompt and a sorted pair of assistant turn sequences. Sorting the pair makes A/B swaps hash the same way. Turn order within each response stays intact. The fingerprint excludes the vote, ID, and model names so the same comparison with distinct votes receives the same fingerprint. Repeated comparisons and conflicting votes remain in the output.
- The splitter copies original record lines to gzip-compressed JSON Lines files in source order within each split. Gzip timestamps are fixed. The manifest records the seed, library versions, fold mapping, SHA-256 checksums of the compressed input and outputs, and the split assignment for each source ID. The three datasets and identifier-bearing manifest are under ignored `data/splits/`.

## Verification

The full output read matched every source row byte for byte exactly once, including labels, and checked the manifest against the actual files and regenerated fold assignments. Every split pair had zero overlapping source IDs, normalized prompt groups, or order-independent comparison fingerprints. All 12 tests passed, including five splitter tests covering group isolation, completeness, repeatability, labels, file round trips, and the swapped-pair check.

To reproduce from the repository root in PowerShell:

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.split_dataset
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

## Limitations

Grouping checks exact equality under the preprocessing normalization, which preserves case and whitespace other than line endings. Paraphrases, shared templates, and other semantic relationships can still cross splits. The split is stratified by the three target classes and grouped by prompt. It does not enforce balance by model matchup, text length, or topic. Reproducing the same assignments requires the same input order and library versions.

Validation and test records remain unaugmented. No TF-IDF fitting, training, or response-swap augmentation was performed.
