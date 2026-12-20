# Day 3 ? GPU feasibility benchmark

**Completed successfully on PADUM.** One Tesla V100-PCIE-32GB completed all six requested sequence-length/microbatch combinations, with both deterministic training-sample dynamic padding and synthetic maximum-length inputs, for 12 successful cases. PBS recorded exit status 0 and 117 seconds of wall time. No full-model training run was launched.

## 1. Device, software and scheduler

| Item | Measured result |
|---|---|
| GPU | Tesla V100-PCIE-32GB |
| NVIDIA driver | 550.90.07 |
| Memory visible to PyTorch | 31.73 GiB (nvidia-smi advertised 32,768 MiB) |
| CUDA runtime / compute capability | 12.1 / 7.0 |
| Precision | FP16 autocast with GradScaler, initial scale 128 |
| Total and trainable parameters | 141,897,219 each |
| Scratch GPU environment | Python 3.10.22, torch 2.3.1+cu121, Transformers 4.46.3, NumPy 1.26.4 |
| SentencePiece / tokenizers / safetensors | 0.2.0 / 0.20.3 / 0.8.0 |
| Hub / Accelerate / SciPy | 0.36.2 / 1.1.0 / 1.15.3 |

PyTorch reported BF16 support, which may include emulation. The device has compute capability 7.0, so the benchmark chose native FP16. No native BF16 benchmark was performed.

| Attempt | Queue and resource family | Scheduler outcome |
|---|---|---|
| Preferred A100 | debug, Icelake | Queued for 2 min 50 s of eligible time; insufficient GPU resource and no estimated start. Cancelled while queued. |
| V100 alternative | standard, Skylake | Submission rejected because the departmental project already had the maximum number of jobs in that queue. |
| V100 initial | debug, Skylake | Started after 1 s (3 s eligible time), then failed after 2 s of wall time due to the Python binary's glibc 2.28 requirement. Actual V100 device and driver were identified. |
| V100 compatible retry | debug, Skylake | Started after 1 s (3 s eligible time), completed in 117 s, exit status 0. |

The departmental allocation is active, permission was confirmed, and its displayed shared Cost balance covers the planning budget. The debug queue accepted the short benchmark. Production queue admission remains unresolved because standard rejected the job-count request. Exact project balances and private scheduler details remain in the ignored feasibility report. No duplicate jobs were active.

## 2. Offline environment recovery and integrity

The original dedicated scratch Python 3.11 environment installed the staged offline wheels successfully after missing pandas timezone, plotting and HF dependencies were added. CPU imports, NumPy/PyTorch interoperability, checkpoint hashes and tokenizer load passed. All 21 staged wheels and seven source/requirement files matched local SHA-256. Its only remaining pip check warning involved an unused inherited xgboost dependency.

The V100 node rejected the Python 3.11 interpreter because it required glibc 2.28. ELF metadata showed the existing alternate Python 3.10 interpreter and libpython require glibc 2.17; its CUDA Torch libraries require glibc 2.16 or lower. The installed SentencePiece 0.2.3 extension required glibc 2.27. A new isolated scratch venv inherited the alternate CUDA Torch environment read-only and installed a manylinux2014-compatible SentencePiece 0.2.0 wheel. The original environments were never modified. A compatibility-only source change moved the existing message validator into a lightweight shared module and made checkpoint hashing Python 3.10 compatible. All 28 local tests passed afterward.

The compatible venv passed CPU imports, NumPy-to-Torch round-trip, checkpoint manifest verification, and exact encoded-sample SHA-256 comparison at both 256 and 512 tokens against the local original SentencePiece tokenizer. All 16 sampled comparisons matched. The mapped libraries inspected in the compatible venv had no glibc requirement above 2.17. The remaining pip check warning was an unrelated inherited package's setuptools pin. Scikit-learn is absent from the V100 base and was deliberately removed from the benchmark import path; a compatible evaluator dependency will be needed if the later training environment uses sklearn. The exact environment freeze is retained privately.

Successful remote checkpoint and benchmark sample checksums matched local files. The compatible SentencePiece wheel and updated source files also matched their local hashes. The retrieved result and environment freeze were verified byte-for-byte. The pinned pretrained revision is a36c739020e01763fe789b4b85e2df55d6180012.

## 3. Measurement protocol

Each case uses the same initialized weights from the local safe checkpoint, seed 42, effective batch 16, fresh AdamW with learning rate 2e-5 and weight decay 0.01, and gradient accumulation of 16/microbatch. Optimizer foreach was disabled. Each ran two complete warm-up optimizer steps before three measured steps. Actual durations include CPU-to-GPU transfer, forward, backward, finite-value checks and optimizer update with CUDA synchronization. Allocated/reserved maxima include optimizer-state initialization in warm-up and measured steps. Model loading, CPU tokenization and job queue wait are outside the timed step. Both dynamic and maximum workloads used 16 examples per optimizer step. Dynamic workload used the same deterministic 16 training comparisons; maximum workload used synthetic IDs. All reported losses were finite, every checked optimizer step changed classifier weights, and all 12 cases completed without OOM.

| Max length | Microbatch | Accumulation | Workload | Actual padded lengths | Median step (s) | Examples/s | Peak allocated GiB | Peak reserved GiB |
|---:|---:|---:|---|---|---:|---:|---:|---:|
| 256 | 8 | 2 | dynamic | 256, 256 | 0.1190 | 134.49 | 3.32 | 4.16 |
| 256 | 8 | 2 | maximum | 256, 256 | 0.1166 | 137.26 | 3.32 | 4.16 |
| 256 | 4 | 4 | dynamic | 256, 256, 256, 256 | 0.2022 | 79.14 | 2.90 | 3.61 |
| 256 | 4 | 4 | maximum | 256, 256, 256, 256 | 0.2127 | 75.23 | 2.90 | 3.61 |
| 256 | 2 | 8 | dynamic | 256, 256, 256, 256, 256, 256, 256, 256 | 0.4078 | 39.24 | 2.88 | 3.37 |
| 256 | 2 | 8 | maximum | 256, 256, 256, 256, 256, 256, 256, 256 | 0.4121 | 38.83 | 2.88 | 3.37 |
| 512 | 8 | 2 | dynamic | 512, 512 | 0.2107 | 75.93 | 4.90 | 5.47 |
| 512 | 8 | 2 | maximum | 512, 512 | 0.2124 | 75.32 | 4.91 | 5.47 |
| 512 | 4 | 4 | dynamic | 512, 512, 512, 512 | 0.2469 | 64.79 | 3.60 | 4.09 |
| 512 | 4 | 4 | maximum | 512, 512, 512, 512 | 0.2502 | 63.94 | 3.60 | 4.09 |
| 512 | 2 | 8 | dynamic | 512, 512, 512, 512, 512, 408, 512, 511 | 0.4047 | 39.54 | 2.95 | 3.78 |
| 512 | 2 | 8 | maximum | 512, 512, 512, 512, 512, 512, 512, 512 | 0.3822 | 41.87 | 2.94 | 3.78 |

## 4. Recommended initial training configuration

| Parameter | Recommendation |
|---|---|
| GPU | The measured Tesla V100 32 GB on PADUM, subject to production queue admission |
| Maximum sequence length | 512 |
| Microbatch / gradient accumulation | 8 / 2 |
| Effective batch | 16 |
| Precision | FP16 with GradScaler |
| Dynamic padding | Enabled |
| Gradient checkpointing | Disabled initially |
| Epoch budget | One matched-budget epoch per experiment, second subject to development performance and approval |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01, seed 42 |

At 512/8 the measured dynamic rate was 75.93 examples/s; maximum-length rate was 75.32 examples/s. The maximum measured reserved memory was 5.47 GiB, leaving 26.26 GiB (82.8%) of visible capacity. No gradient checkpointing was required. This was the fastest tested 512-token configuration, and the training-only audit favors 512 for retention. A100 is still a hardware alternative, with BF16 and identical optimization settings if allocated, but no A100 performance measurements were obtained.

## 5. Estimated full experiment duration

Use the slower of the two measured preferred-configuration rates, 75.32 examples/s, as the benchmark extrapolation. These measurements repeated 16 examples with warmed kernels, so full-data reading, tokenization, checkpointing, variable host load and long-run behavior can reduce the actual rate. A conservative scenario assumes half that throughput. Training uses 45,977 comparisons per epoch per run, approximately 2,874 optimizer updates at effective batch 16 with a final partial batch. Match the standard and swap-augmented runs on optimizer update budget, effective batch, sequence length, schedule and initialization.

Inference speed has not been measured. The following estimates assume inference is twice training throughput, one ordinary development evaluation per epoch per model, and later ordinary plus symmetric inference for all development, calibration and test comparisons. Add 15% headroom to execution totals. Calibration fitting itself is outside the GPU estimate. Scheduler wait, environment staging, software failures and checkpoint persistence are separate from execution time.

| Throughput scenario | Epochs/model | One training epoch (min) | Both training runs (h) | Estimated inference (h) | Total GPU-hours including 15% overhead |
|---|---:|---:|---:|---:|---:|
| Measured-rate extrapolation | 1 | 10.2 | 0.34 | 0.14 | 0.55 |
| Measured-rate extrapolation | 2 | 10.2 | 0.68 | 0.16 | 0.96 |
| Conservative 50% rate | 1 | 20.3 | 0.68 | 0.28 | 1.11 |
| Conservative 50% rate | 2 | 20.3 | 1.36 | 0.31 | 1.92 |

A practical reservation of 2?3 GPU-hours for the two one-epoch runs and 3?4 for the two-epoch pair allows additional contingency. Both fit the previously planned 15 GPU-hour budget. The successful short benchmark used about 0.0325 GPU-hours of reported wall time, plus the 2-second failed GPU start. Production queue eligibility and waiting time are the remaining deadline risk. The deadline is feasible in compute terms if authorized production access starts in time.

## 6. Reproduction and next action

The benchmark command executed inside the PBS allocation:

~~~bash
python -B -m src.gpu_benchmark --checkpoint "$PR_CHECKPOINT" --sample "$PR_SAMPLE" --output "$PR_OUTPUT" --seconds 660
~~~

The successful PBS request used the authorized project, debug queue, select=1:ncpus=4:ngpus=1:mem=16gb:centos=skylake, and walltime=00:15:00. The compatible interpreter was the new scratch Python 3.10 venv based on the existing CUDA-12.1 environment, with the glibc-2.17 SentencePiece wheel installed offline. No changes were made to either pre-existing Conda environment. Full freeze and actual job logs remain private. For the later milestone, seek admission to an authorized production queue with confirmed project capacity. If standard remains blocked, use an authorized Kaggle fallback. Obtain user approval before initiating either full training run.

[Machine-readable measured GPU results](gpu_benchmark.json) ? [Token retention report](transformer_data_summary.md)
