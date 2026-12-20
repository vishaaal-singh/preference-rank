"""Short synthetic/training-only CUDA benchmark for the three-way cross-encoder."""
import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForSequenceClassification

from .stage_deberta import digest
from .transformer_data import (
    BalancedTokenizer, CLASS_NAMES, collate_examples, load_tokenizer, read_tokenized,
)

SEED = 42
EFFECTIVE_BATCH = 16
CONFIGS = ((512, 8), (256, 8), (512, 4), (256, 4), (512, 2), (256, 2))


def verify_checkpoint(checkpoint):
    manifest = json.loads((checkpoint / "checkpoint_manifest.json").read_bytes())
    for name, checksum in manifest["files"].items():
        if digest(checkpoint / name) != checksum:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
    return manifest


def gpu_info(device):
    props = torch.cuda.get_device_properties(device)
    return {"model": props.name, "vram_gib": props.total_memory / 2**30,
            "compute_capability": [props.major, props.minor],
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "cuda_runtime": torch.version.cuda}


def choose_precision(info):
    if info["compute_capability"][0] >= 8 and info["bf16_supported"]:
        return "bf16", torch.bfloat16
    if info["compute_capability"][0] >= 7:
        return "fp16", torch.float16
    raise RuntimeError("The selected GPU does not support our mixed-precision training plan")


def synthetic_batches(tokenizer, length, microbatch):
    generator = torch.Generator().manual_seed(SEED)
    ids = torch.randint(100, tokenizer.vocab_size, (EFFECTIVE_BATCH, length), generator=generator)
    ids[:, 0] = tokenizer.cls_token_id
    ids[:, -1] = tokenizer.sep_token_id
    labels = torch.arange(EFFECTIVE_BATCH) % 3
    return [{"input_ids": ids[i:i+microbatch], "attention_mask": torch.ones_like(ids[i:i+microbatch]),
             "labels": labels[i:i+microbatch]}
            for i in range(0, EFFECTIVE_BATCH, microbatch)]


def dynamic_batches(pipeline, tokenized, length, microbatch):
    examples = [pipeline.encode(sample, length) for sample in tokenized]
    return [collate_examples(examples[i:i+microbatch], pipeline.tokenizer)
            for i in range(0, EFFECTIVE_BATCH, microbatch)]


def optimizer_step(model, optimizer, scaler, batches, dtype, device):
    optimizer.zero_grad(set_to_none=True)
    initial = model.classifier.weight.detach().clone()
    previous_scale = scaler.get_scale()
    loss_values = []
    for cpu_batch in batches:
        batch = {key: value.to(device) for key, value in cpu_batch.items()}
        with torch.autocast(device_type="cuda", dtype=dtype):
            result = model(**batch)
            loss = result.loss / len(batches)
        if not torch.isfinite(result.logits).all() or not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite forward logits or cross-entropy")
        scaler.scale(loss).backward()
        loss_values.append(float(result.loss.detach().float()))
    scaler.unscale_(optimizer)
    # Validate the whole gradient norm without altering finite gradient values.
    torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < previous_scale or torch.equal(initial, model.classifier.weight):
        raise FloatingPointError("AdamW did not update the classifier")
    if not torch.isfinite(model.classifier.weight).all():
        raise FloatingPointError("Nonfinite classifier parameters")
    return float(np.mean(loss_values))


def run_case(model, initial_state, batches, precision, dtype, device, warmup, measured, deadline):
    if time.monotonic() >= deadline:
        return {"status": "time_budget_exhausted"}
    model.load_state_dict(initial_state)
    model.train()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16", init_scale=128)
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        if time.monotonic() >= deadline:
            return {"status": "time_budget_exhausted_during_warmup"}
        optimizer_step(model, optimizer, scaler, batches, dtype, device)
    torch.cuda.synchronize(device)
    if not optimizer.state:
        raise RuntimeError("AdamW optimizer state was not initialized")
    warm_alloc = torch.cuda.max_memory_allocated(device)
    warm_res = torch.cuda.max_memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    elapsed = []
    losses = []
    for _ in range(measured):
        if time.monotonic() >= deadline:
            break
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        losses.append(optimizer_step(model, optimizer, scaler, batches, dtype, device))
        torch.cuda.synchronize(device)
        elapsed.append(time.perf_counter() - start)
    if not elapsed:
        return {"status": "time_budget_exhausted_before_measurement"}
    median = statistics.median(elapsed)
    return {
        "status": "ok" if len(elapsed) == measured else "partial_timing",
        "warmup_steps": warmup, "measured_steps": len(elapsed),
        "median_step_seconds": median, "examples_per_second": EFFECTIVE_BATCH / median,
        "peak_allocated_gib": max(warm_alloc, torch.cuda.max_memory_allocated(device)) / 2**30,
        "peak_reserved_gib": max(warm_res, torch.cuda.max_memory_reserved(device)) / 2**30,
        "losses": losses, "actual_padded_lengths": [batch["input_ids"].shape[1] for batch in batches],
        "finite_forward_backward_and_update": True,
    }


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(args):
    deadline = time.monotonic() + args.seconds
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable; run inside an authorized GPU allocation")
    if args.warmup < 1 or args.steps < 1 or args.seconds < 1:
        raise ValueError("Warmup, measured steps and time budget must be positive")
    device = torch.device("cuda:0")
    info = gpu_info(device)
    precision, dtype = choose_precision(info)
    manifest = verify_checkpoint(args.checkpoint)
    torch.manual_seed(SEED)
    tokenizer = load_tokenizer(args.checkpoint)
    pipeline = BalancedTokenizer(tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, local_files_only=True, use_safetensors=True, num_labels=3,
        id2label=CLASS_NAMES, label2id={name: label for label, name in CLASS_NAMES.items()},
        trust_remote_code=False,
    )
    if model.config.id2label != CLASS_NAMES:
        raise ValueError("Unexpected label mapping")
    initial_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.to(device)
    if not all(p.device == device for p in model.parameters()):
        raise RuntimeError("Model placement mismatch")
    sampled = None
    if args.sample:
        sampled = list(read_tokenized(args.sample, pipeline))
        if len(sampled) != EFFECTIVE_BATCH:
            raise ValueError("Expected a deterministic 16-row training sample")
    report = {
        "seed": SEED, "status": "running", "checkpoint_revision": manifest["revision"],
        "gpu": info, "precision": precision, "effective_batch_size": EFFECTIVE_BATCH,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "numpy": np.__version__},
        "sample_sha256": digest(args.sample) if args.sample else None,
        "cases": [],
    }
    save_report(args.output, report)
    for length, microbatch in CONFIGS:
        workloads = ("dynamic", "maximum") if sampled is not None else ("maximum",)
        for workload in workloads:
            if time.monotonic() >= deadline:
                report["status"] = "time_budget_exhausted"
                save_report(args.output, report)
                return
            batches = (dynamic_batches(pipeline, sampled, length, microbatch)
                       if workload == "dynamic" else synthetic_batches(tokenizer, length, microbatch))
            result = {"sequence_length": length, "microbatch": microbatch,
                      "gradient_accumulation": EFFECTIVE_BATCH // microbatch,
                      "workload": workload, "precision": precision}
            try:
                result.update(run_case(model, initial_state, batches, precision, dtype, device,
                                       args.warmup, args.steps, deadline))
            except torch.cuda.OutOfMemoryError:
                result.update(status="oom")
            except (FloatingPointError, RuntimeError) as error:
                result.update(status="failed", error=str(error))
            finally:
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
            report["cases"].append(result)
            save_report(args.output, report)
            print(json.dumps(result), flush=True)
    report["status"] = "completed"
    save_report(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=660)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    run(parser.parse_args())
