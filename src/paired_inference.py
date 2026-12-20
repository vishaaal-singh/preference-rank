"""Paired development inference and measured latency on matched GPU conditions."""
import argparse
import json
from pathlib import Path
import time
import hashlib

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

from .augmentation import load_swapped_cache
from .gpu_benchmark import gpu_info
from .stage_deberta import digest
from .symmetric_inference import symmetric_probabilities
from .train_transformer import load_cache, state_hash
from .transformer_data import BalancedTokenizer, load_tokenizer, collate_examples


def predict_batch(model, examples, tokenizer, device):
    model.eval()
    batch = collate_examples(examples, tokenizer)
    inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                enabled=device.type == "cuda"):
        logits = model(**inputs).logits
    return logits.float().softmax(-1).cpu().numpy()


def predict_records(model, records, tokenizer, device, batch_size=8):
    return np.concatenate([predict_batch(model, [r[1] for r in records[i:i + batch_size]], tokenizer, device)
                           for i in range(0, len(records), batch_size)])


def latency(model, normal, swapped, tokenizer, device, batch=8, warmup=5, timed=30):
    indices = np.random.default_rng(42).integers(0, len(normal) - batch + 1, warmup + timed)
    result = {}
    for name in ("ordinary", "symmetric"):
        elapsed = []
        for i, start in enumerate(indices):
            a = [r[1] for r in normal[start:start + batch]]
            b = [r[1] for r in swapped[start:start + batch]]
            torch.cuda.synchronize(device)
            begin = time.perf_counter()
            p = predict_batch(model, a, tokenizer, device)
            if name == "symmetric":
                symmetric_probabilities(p, predict_batch(model, b, tokenizer, device))
            torch.cuda.synchronize(device)
            duration = time.perf_counter() - begin
            if i >= warmup:
                elapsed.append(duration)
        result[name] = {"median_ms": float(np.median(elapsed)*1000),
                        "p95_ms": float(np.quantile(elapsed,.95)*1000),
                        "examples_per_second": float(batch*len(elapsed)/sum(elapsed)),
                        "batch_size": batch, "warmup": warmup, "timed_iterations": timed,
                        "tokenization_included": False, "padding_and_transfer_included": True}
    return result


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_bytes())
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    assert "V100" in torch.cuda.get_device_name(device)
    assert digest(args.dev) == config["dev_sha256"]
    tokenizer = load_tokenizer(args.checkpoint)
    pipeline = BalancedTokenizer(tokenizer)
    normal = load_cache(args.dev, config["dev_sha256"], pipeline, config, args.cache)
    swapped = load_swapped_cache(args.dev, config["dev_sha256"], pipeline, config, args.cache, normal)
    assert len(normal) == len(swapped) == 4022
    results = {}
    for name, directory in (("standard", args.standard), ("augmented", args.augmented)):
        training = json.loads((directory / "metrics.json").read_bytes())
        assert digest(directory / "final/model.safetensors") == training["artifact_sha256"]["final/model.safetensors"]
        model = AutoModelForSequenceClassification.from_pretrained(directory / "final", local_files_only=True,
                                                                    use_safetensors=True).to(device)
        initial = state_hash(model)
        assert initial == training["final_state_sha256"]
        p = predict_records(model, normal, tokenizer, device)
        q = predict_records(model, swapped, tokenizer, device)
        existing = [json.loads(line) for line in (directory / "development_predictions.jsonl").read_text().splitlines()]
        assert all(e["id"] == r[0] and e["label"] == r[1].label for e,r in zip(existing,normal))
        saved = np.array([e["probabilities"] for e in existing])
        difference = float(np.max(np.abs(saved-p)))
        assert difference < 1e-3, difference
        measurement = latency(model, normal, swapped, tokenizer, device)
        assert state_hash(model) == initial and not model.training
        with (args.output / (name + "_paired.jsonl")).open("w", encoding="utf-8") as stream:
            for (identifier, a), (_, b), orig, reverse in zip(normal, swapped, p, q):
                stream.write(json.dumps({"id": identifier, "label": a.label, "swapped_label": b.label,
                                         "original": orig.tolist(), "swapped": reverse.tolist()}) + "\n")
        results[name] = {"latency": measurement, "checkpoint_state_sha256": initial,
                         "checkpoint_file_sha256": training["artifact_sha256"]["final/model.safetensors"],
                         "ordinary_prediction_max_delta": difference,
                         "paired_sha256": digest(args.output / (name + "_paired.jsonl"))}
        del model
        torch.cuda.empty_cache()
    import platform, transformers
    results["gpu"] = gpu_info(device)
    results["versions"] = {"python": platform.python_version(), "torch": torch.__version__,
                           "transformers": transformers.__version__, "numpy": np.__version__}
    (args.output / "latency.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "checkpoint", "standard", "augmented", "dev", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
