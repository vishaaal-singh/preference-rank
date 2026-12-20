# Response-swap augmentation experiment

One additional two-epoch full fine-tuning run, E3, with replacement-style swaps. Both models used the original saved initial checkpoint, the same 45,977 examples per epoch, exact epoch order hashes, the same V100 model and software versions, FP16 and the same 575-update warmup/decay schedule.

Dedicated augmentation seed 20261219. Probability 0.5. One independent draw per row and epoch. Swapped labels are 0↔1 and 2↔2. Existing balanced tokenization independently serializes both orientations. No augmented development examples enter fitting.

| Epoch | Original class | Exposures | Swaps | Swap rate |
|---:|---|---:|---:|---:|
| 1 | A wins | 16,050 | 8,040 | 50.09% |
| 1 | B wins | 15,720 | 7,988 | 50.81% |
| 1 | Tie | 14,207 | 7,062 | 49.71% |
| 1 | Total | 45,977 | 23,090 | 50.22% |
| 2 | A wins | 16,050 | 8,064 | 50.24% |
| 2 | B wins | 15,720 | 7,879 | 50.12% |
| 2 | Tie | 14,207 | 7,179 | 50.53% |
| 2 | Total | 45,977 | 23,122 | 50.29% |

| Measure | E1 | E3 |
|---|---:|---:|
| Exposures | 91954 | 91954 |
| Successful updates | 5748 | 5748 |
| Skipped updates | 0 | 0 |
| Nonpadding tokens | 3.60694e+07 | 3.60694e+07 |
| Training loss | 1.06974 | 1.06792 |
| Examples/s (training/evaluation intervals) | 66.396 | 66.5324 |
| Peak allocated GiB | 4.91533 | 4.91081 |
| Peak reserved GiB | 5.52344 | 5.83984 |

- E1 clipping frequency (pre-clip norm > 1): 100.00%, median norm 2.9951.
- E3 clipping frequency (pre-clip norm > 1): 100.00%, median norm 3.0361.

E3 memory peaks cover the resumed invocation because peak counters were reset at continuation; the earlier allocation peak was not recorded.
E3 training allocation/process time 1689s (0.4692 GPU-hours).
The GPU smoke verified swapped inputs, nontrivial parameter updates and exact restoration of original weights and RNG before the first training exposure. Final checkpoint reload and file hashes were verified.

See bias_metrics.json for full update history, checkpoint evaluations, augmentation decisions hash and matched configurations.

Reproduction from project root

```text
python -B -m src.train_augmented --config config/augmented_v100.json --checkpoint checkpoint --initial standard_run/initial.safetensors --train train.jsonl.gz --dev development_validation.jsonl.gz --cache cache --output augmented_run
```
