# PreferenceRank · Day 1 EDA

Executed on 2026-12-09 using Python 3.11.9, pandas 3.1.2, and matplotlib 3.11.2. Source is `data/raw/train.csv` with SHA-256 `0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2`. The data has **57,477 comparisons**, 9 columns, and an estimated 190.7 MiB pandas footprint.

## Data quality and conversation structure

- CSV missing cells total **0**. Malformed JSON cells total **0**. Text fields failing the nonempty string-array check number **0 prompts**, **111 A responses**, and **120 B responses**. JSON null turns occurred in 111 A fields and 120 B fields. Blank string turns appeared in 5 prompt, 22 A, and 24 B fields. All three text fields passed the string-array check on 57,316 rows.
- There are **0** exact duplicate rows and **7** extra identical rows when ignoring ID. Among 57,477 valid prompts, **3,118** exact decoded prompt groups recur, covering **8,861** rows and 5,743 occurrences beyond the first per group.
- There are **49,938** single-turn and **7,539** multi-turn prompts, with a maximum of 36 turns, 0 zero-turn prompts, and 0 unknown. At least one response turn count differs from its prompt in **0 / 57,477** comparisons with three countable arrays. The remaining 0 rows cannot be compared by this rule.

## Votes and length

| Outcome | Votes | Share of valid votes |
|---|---:|---:|
| A wins | 20,064 | 34.91% |
| B wins | 19,652 | 34.19% |
| Tie | 17,761 | 30.90% |

**57,477** valid votes and **0** invalid label rows. The A-minus-B gap is **+0.72 percentage points** over all valid votes. A receives **50.52%** of 39,716 decisive votes.

| Valid text field | Median characters | Median words | 99th percentile words | Max words |
|---|---:|---:|---:|---:|
| prompt | 91 | 16 | 666.0 | 4,809 |
| response_a | 1,036 | 169 | 1,029.0 | 9,184 |
| response_b | 1,043 | 171 | 1,045.4 | 8,173 |

With a pooled 99th percentile cutoff of **more than 1,035.8 words**, 563 A responses and 585 B responses were flagged, covering 826 comparisons.

The paired length analysis covers **57,316** comparisons, with 161 excluded from this statistic by its measurable-response and valid-vote criteria. The longer response won **24,046 / 39,171 (61.39%)** decisive unequal-length votes. The shorter response won 15,125. There were **17,117** unequal-length ties. Including those ties, the longer-response win share was **42.72%**. Equal-length comparisons accounted for **1,028** rows and 594 ties.

| A minus B words | A wins | B wins | Ties | A win share |
|---|---:|---:|---:|---:|
| ≤−201 | 825 | 2,295 | 847 | 20.80% |
| −200 to −51 | 3,394 | 5,840 | 3,589 | 26.47% |
| −50 to −1 | 3,414 | 3,759 | 4,104 | 30.27% |
| 0 | 219 | 215 | 594 | 21.30% |
| 1 to 50 | 4,022 | 3,398 | 4,163 | 34.72% |
| 51 to 200 | 5,897 | 3,305 | 3,583 | 46.12% |
| ≥201 | 2,233 | 789 | 831 | 57.95% |

## Model metadata

There are **64** model names across both positions, **1,275** unordered matchups, and **2,454** ordered matchups. The most frequent model is `gpt-4-1106-preview` (7,387 appearances), and the most frequent unordered matchup is `claude-2.1 vs gpt-4-1106-preview` (1,073 comparisons). Model identities are for descriptive analysis only.

## Limitations and next steps

- Group exact decoded prompts in the later split so a repeated conversation prompt cannot appear on both sides. Consider a separately documented near-duplicate rule because exact matching misses paraphrases and whitespace variants.
- Decide how to represent JSON nulls and blank turns before feature extraction. Preserve turn boundaries and keep the alignment check for future data.
- Measure actual tokenizer lengths before setting a truncation budget and document how that budget treats the prompt and both responses. Word counts are a rough proxy, especially for code and multilingual text.
- Evaluate per-class behavior and probability metrics during the baseline milestone. The raw A/B gap and length association can reflect matchup mix, prompt difficulty, response quality, or other factors. An observational comparison cannot establish a causal length or position effect.
- Keep model identities out of predictive inputs. Use them for descriptive slices when assessing model behavior.

This phase used the raw CSV read-only. No samples were removed, no split was created, and no model was trained.

## Figures

- [Vote distribution](figures/eda/class_distribution.png)
- [Prompt turn counts](figures/eda/prompt_turns.png)
- [Text-length distributions](figures/eda/text_lengths.png)
- [Outcomes by signed length gap](figures/eda/length_gap_outcomes.png)
- [Model appearances](figures/eda/model_appearances.png)
