"""Matched two-epoch budget with the original saved initialization."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch
import transformers
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from .gpu_benchmark import verify_checkpoint, gpu_info
from .stage_deberta import digest
from .train_transformer import (
    checkpoint, evaluate, load_cache, optimizer_for, restore, seed_all, state_hash, update,
)
from .transformer_data import BalancedTokenizer, CLASS_NAMES, load_tokenizer


def epoch_orders(size, seed, epochs):
    rng = np.random.default_rng(seed)
    return [rng.permutation(size).tolist() for _ in range(epochs)]


def batch_indices(orders, step, effective_batch):
    updates_per_epoch = math.ceil(len(orders[0]) / effective_batch)
    epoch, local_step = divmod(step, updates_per_epoch)
    start = local_step * effective_batch
    return orders[epoch][start:start + effective_batch]


def run(args):
    start = time.monotonic()
    config = json.loads(args.config.read_bytes())
    assert config["epochs"] == 2
    torch.set_num_threads(config.get("cpu_threads", 4))
    assert digest(Path(__file__).with_name("transformer_data.py")) == config["format_sha256"]
    manifest = verify_checkpoint(args.checkpoint)
    assert manifest["revision"] == config["revision"]
    assert digest(args.initial) == config["initial_file_sha256"]
    device = torch.device("cuda:0")
    assert torch.cuda.is_available() and config["gpu_name_contains"] in torch.cuda.get_device_name(device)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "metrics.json").exists():
        raise FileExistsError("Completed run already exists")
    tokenizer = load_tokenizer(args.checkpoint)
    pipeline = BalancedTokenizer(tokenizer)
    train = load_cache(args.train, config["train_sha256"], pipeline, config, args.cache)
    dev = load_cache(args.dev, config["dev_sha256"], pipeline, config, args.cache)
    assert len(train) == 45977 and len(dev) == 4022
    batch_size = config["microbatch"] * config["accumulation"]
    orders = epoch_orders(len(train), config["seed"], config["epochs"])
    steps_per_epoch = math.ceil(len(train) / batch_size)
    total = steps_per_epoch * config["epochs"]
    assert total == 5748
    assert hashlib.sha256(json.dumps(orders[0]).encode()).hexdigest() == config["first_epoch_order_sha256"]
    seed_all(config["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, local_files_only=True, use_safetensors=True, num_labels=3,
        id2label=CLASS_NAMES, label2id={v:k for k,v in CLASS_NAMES.items()})
    model.load_state_dict(load_file(args.initial), strict=True)
    assert state_hash(model) == config["initial_state_sha256"]
    model.to(device)
    optimizer = optimizer_for(model, config)
    scheduler = get_linear_schedule_with_warmup(optimizer, config["warmup_updates"], total)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    resume = args.output / "resume.pt"
    if resume.exists():
        progress = restore(resume, model, optimizer, scheduler, scaler)
        assert progress["config"] == config
    else:
        progress = {"next": 0, "updates": 0, "skipped": 0, "examples": 0, "tokens": 0,
                    "history": [], "development": [], "seconds": 0, "config": config,
                    "initial_state_sha256": config["initial_state_sha256"]}
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    interval = time.monotonic()
    marks = {math.ceil(total * fraction) for fraction in (.125, .25, .375, .5, .625, .75, .875, 1)}
    for step in range(progress["next"], total):
        indices = batch_indices(orders, step, batch_size)
        entry = update(model, optimizer, scheduler, scaler, [train[i][1] for i in indices],
                       tokenizer, device, config["microbatch"])
        progress["history"].append(entry)
        progress["next"] = step + 1
        progress["updates"] += not entry["skipped"]
        progress["skipped"] += entry["skipped"]
        progress["examples"] += entry["examples"]
        progress["tokens"] += entry["tokens"]
        if (step + 1) % 100 == 0:
            print(step + 1, entry, flush=True)
        if step + 1 in marks:
            result = evaluate(model, dev, tokenizer, device,
                              args.output / "development_predictions.jsonl" if step + 1 == total else None)
            progress["development"].append({"step": step + 1, **result})
            progress["seconds"] += time.monotonic() - interval
            checkpoint(resume, model, optimizer, scheduler, scaler, progress)
            interval = time.monotonic()
            print("DEV", step + 1, result, flush=True)
            # Leave time to save and resume cleanly within a short queue allocation.
            if step + 1 < total and time.monotonic() - start >= config.get("max_invocation_seconds", math.inf):
                print("PAUSED AT CHECKPOINT", step + 1, flush=True)
                return
    assert progress["next"] == 5748 and progress["examples"] == 91954
    model.save_pretrained(args.output / "final", safe_serialization=True)
    tokenizer.save_pretrained(args.output / "final")
    progress["gpu"] = gpu_info(device)
    progress["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
    progress["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
    progress["versions"] = {"python": platform.python_version(), "torch": torch.__version__,
                            "transformers": transformers.__version__, "numpy": np.__version__}
    progress["sampler"] = {"algorithm": "sequential permutations from numpy.default_rng",
                           "seed": config["seed"], "epoch_order_sha256": [
                               hashlib.sha256(json.dumps(order).encode()).hexdigest() for order in orders]}
    progress["final_state_sha256"] = state_hash(model)
    reload = AutoModelForSequenceClassification.from_pretrained(args.output / "final",
                                                                local_files_only=True, use_safetensors=True)
    assert state_hash(reload) == progress["final_state_sha256"]
    progress["artifact_sha256"] = {str(p.relative_to(args.output)): digest(p) for p in
                                   (resume, args.output / "final/model.safetensors",
                                    args.output / "development_predictions.jsonl")}
    progress["training_loss"] = sum(x["loss"] * x["examples"] for x in progress["history"]) / progress["examples"]
    progress["wall_seconds_this_invocation"] = time.monotonic() - start
    progress["examples_per_second"] = progress["examples"] / progress["seconds"]
    progress["selected_budget"] = 2 if progress["development"][-1]["log_loss"] <= config["development_target"] and not progress["skipped"] else 1
    (args.output / "metrics.json").write_text(json.dumps(progress, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "checkpoint", "initial", "train", "dev", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())

