"""Controlled training-only learning diagnostic using the standard update path."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForSequenceClassification, get_constant_schedule_with_warmup

from .train_transformer import (
    seed_all, state_hash, load_cache, optimizer_for, update, evaluate,
)
from .transformer_data import BalancedTokenizer, CLASS_NAMES, load_tokenizer
from .gpu_benchmark import verify_checkpoint, gpu_info
from .stage_deberta import digest


def parameter_changes(initial, final):
    result = {}
    for name, before in initial.items():
        after = final[name].detach().cpu()
        assert torch.isfinite(after).all(), name
        delta = torch.linalg.vector_norm(after.float() - before.float()).item()
        norm = torch.linalg.vector_norm(before.float()).item()
        result[name] = {"delta_norm": delta, "initial_norm": norm,
                        "relative_change": delta / max(norm, 1e-12)}
    return result


def sample_training(records, seed, count):
    # Exclude every encoded input with conflicting labels, then select unique inputs.
    labels = collections.defaultdict(set)
    for _, example in records:
        labels[example.input_ids].add(example.label)
    rng = np.random.default_rng(seed)
    seen = set()
    buckets = [[], [], []]
    for index in rng.permutation(len(records)):
        record = records[index]
        example = record[1]
        if len(labels[example.input_ids]) != 1 or example.input_ids in seen:
            continue
        seen.add(example.input_ids)
        buckets[example.label].append(record)
    selected = [row for label, bucket in enumerate(buckets)
                for row in bucket[:count // 3 + (label < count % 3)]]
    assert len(selected) == count
    return selected


def run(args):
    start = time.monotonic()
    config = json.loads(args.config.read_bytes())
    standard = json.loads(args.standard_config.read_bytes())
    manifest = verify_checkpoint(args.checkpoint)
    assert manifest["revision"] == standard["revision"]
    assert digest(args.initial) == config["initial_file_sha256"]
    assert digest(args.final) == config["final_file_sha256"]
    assert digest(Path(__file__).with_name("transformer_data.py")) == standard["format_sha256"]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config.get("cpu_threads", 2))
    seed_all(standard["seed"])
    model, info = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, local_files_only=True, use_safetensors=True,
        num_labels=3, id2label=CLASS_NAMES,
        label2id={v: k for k, v in CLASS_NAMES.items()}, output_loading_info=True)
    initial = load_file(args.initial)
    pretrained = load_file(args.checkpoint / "model.safetensors")
    expected = {"classifier.bias", "classifier.weight", "pooler.dense.bias", "pooler.dense.weight"}
    assert set(info["missing_keys"]) == expected and not info["mismatched_keys"] and not info["error_msgs"]
    encoder_keys = [key for key in initial if key.startswith("deberta.")]
    mismatch = []
    for key in encoder_keys:
        source_key = key if key in pretrained else key.removeprefix("deberta.")
        if source_key not in pretrained or not torch.equal(initial[key], pretrained[source_key].to(initial[key].dtype)):
            mismatch.append(key)
    assert not mismatch, mismatch
    del pretrained
    regenerated_hash = state_hash(model)
    model.load_state_dict(initial, strict=True)
    assert state_hash(model) == config["initial_state_sha256"]
    if args.verified_audit:
        original_audit = json.loads(args.verified_audit.read_bytes())
        assert original_audit["regenerated_state_sha256"] == config["initial_state_sha256"]
        assert original_audit["encoder_tensors_exact"] == len(encoder_keys)
    else:
        assert regenerated_hash == config["initial_state_sha256"]
    tokenizer = load_tokenizer(args.checkpoint)
    embedding_rows = model.get_input_embeddings().num_embeddings
    assert max(tokenizer.get_vocab().values()) < embedding_rows
    optimizer = optimizer_for(model, standard)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    assert len({id(p) for p in params}) == len(params)
    assert {id(p) for p in params} == {id(p) for p in model.parameters() if p.requires_grad}
    assert all(p.requires_grad for p in model.parameters())
    final = load_file(args.final)
    changes = parameter_changes(initial, final)
    del final
    audit = {"loading_info": info, "encoder_tensors_exact": len(encoder_keys),
             "regenerated_state_sha256": regenerated_hash, "restored_state_sha256": config["initial_state_sha256"], "embedding_rows": embedding_rows,
             "tokenizer_size": len(tokenizer), "trainable_parameters": sum(p.numel() for p in params),
             "optimizer_tensor_count": len(params), "standard_parameter_changes": changes}
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2))
    if args.audit_only:
        return
    device = torch.device("cuda:0")
    assert config.get("gpu_name_contains", "A100") in torch.cuda.get_device_name(device)
    model.to(device)
    # Build optimizer again after moving the model.
    optimizer = optimizer_for(model, standard)
    scheduler = get_constant_schedule_with_warmup(optimizer, config["warmup_updates"])
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    pipeline = BalancedTokenizer(tokenizer)
    records = load_cache(args.train, standard["train_sha256"], pipeline, standard, args.cache)
    selected = sample_training(records, standard["seed"], config["sample_count"])
    del records
    rng = np.random.default_rng(standard["seed"])
    history, evaluations = [], []
    sample_hash = hashlib.sha256(json.dumps([r[0] for r in selected]).encode()).hexdigest()
    evaluations.append({"step": 0, **evaluate(model, selected, tokenizer, device)})
    torch.cuda.reset_peak_memory_stats(device)
    learning_start = time.monotonic()
    for step in range(1, config["max_updates"] + 1):
        if (step - 1) % 8 == 0:
            permutation = rng.permutation(len(selected))
        offset = (step - 1) % 8 * 16
        examples = [selected[i][1] for i in permutation[offset:offset + 16]]
        entry = update(model, optimizer, scheduler, scaler, examples, tokenizer, device, 8)
        history.append(entry)
        if step in config["evaluation_steps"]:
            measured = {"step": step, **evaluate(model, selected, tokenizer, device)}
            evaluations.append(measured)
            print(measured, flush=True)
            if measured["accuracy"] >= .9 or measured["log_loss"] < .3:
                break
    finished = parameter_changes(initial, model.state_dict())
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              args.output / "diagnostic.safetensors")
    import platform
    import transformers
    result = {"audit": audit, "history": history, "evaluations": evaluations,
              "sample_sha256": sample_hash, "class_counts": dict(collections.Counter(r[1].label for r in selected)),
              "successful_updates": sum(not x["skipped"] for x in history),
              "skipped_updates": sum(x["skipped"] for x in history),
              "diagnostic_parameter_changes": finished, "gpu": gpu_info(device),
              "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
              "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
              "learning_seconds": time.monotonic() - learning_start,
              "wall_seconds": time.monotonic() - start,
              "checkpoint_sha256": digest(args.output / "diagnostic.safetensors"),
              "versions": {"python": platform.python_version(), "torch": torch.__version__,
                           "transformers": transformers.__version__, "numpy": np.__version__},
              "config": config}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "standard-config", "checkpoint", "initial", "final", "train", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--verified-audit", type=Path)
    run(parser.parse_args())



