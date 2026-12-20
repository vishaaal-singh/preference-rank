"""Measure full training-only token lengths and balanced-truncation retention."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import transformers

from .split_dataset import file_hash
from .transformer_data import (
    BalancedTokenizer, MAX_LENGTHS, MODEL_REVISION, load_tokenizer, read_tokenized,
)

ROLES = ("prompt", "response_a", "response_b")


def distribution(values):
    return {name: float(value) for name, value in zip(
        ("median", "p90", "p95", "p99", "maximum"),
        (*np.percentile(values, [50, 90, 95, 99]), max(values)),
    )}


def fraction(retained, original):
    return np.divide(retained, original, out=np.ones_like(retained, dtype=float), where=original != 0)


def summarize_retention(values):
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
        "fractions_in_bins": {
            "0_to_25_percent": float((values < .25).mean()),
            "25_to_50_percent": float(((values >= .25) & (values < .50)).mean()),
            "50_to_75_percent": float(((values >= .50) & (values < .75)).mean()),
            "75_to_below_100_percent": float(((values >= .75) & (values < 1)).mean()),
            "100_percent": float((values == 1).mean()),
        },
    }


def run(checkpoint, source, reports):
    manifest = json.loads((source.parent / "manifest.json").read_bytes())
    if source.name != "train.jsonl.gz" or file_hash(source) != manifest["output_sha256"][source.name]:
        raise ValueError("Source is not the verified original training split")
    tokenizer = load_tokenizer(checkpoint)
    pipeline = BalancedTokenizer(tokenizer)
    original = []
    measured = {limit: [] for limit in MAX_LENGTHS}
    for sample in read_tokenized(source, pipeline):
        full = pipeline.encode(sample, 512)
        original.append((*full.original_counts, full.full_length))
        for limit in MAX_LENGTHS:
            encoded = full if limit == 512 else pipeline.encode(sample, limit)
            swapped = pipeline.encode(sample.swapped(), limit)
            expected = tuple((p, b, a) for p, a, b in encoded.retained_content)
            if (swapped.retained_content != expected or swapped.dropped_turns != encoded.dropped_turns
                    or len(swapped.input_ids) != len(encoded.input_ids)):
                raise AssertionError("Swap equivariance failed")
            measured[limit].append((*encoded.retained_counts, len(encoded.input_ids), encoded.dropped_turns))
        if len(original) % 5000 == 0:
            print(f"Measured {len(original):,} training comparisons", flush=True)
    lengths = np.asarray(original)
    if len(lengths) != manifest["statistics"]["train"]["rows"]:
        raise ValueError("Unexpected training row count")
    statistics = {
        "source_sha256": file_hash(source), "revision": MODEL_REVISION,
        "transformers": transformers.__version__, "tokenizer": type(tokenizer).__name__,
        "rows": len(lengths), "headers_ids": pipeline.headers, "cut_ids": pipeline.cut,
        "lengths": {role: distribution(lengths[:, i])
                    for i, role in enumerate((*ROLES, "total_serialized"))},
        "limits": {},
    }
    directory = reports / "figures/transformer_data"
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, role in enumerate((*ROLES, "total_serialized")):
        sorted_lengths = np.sort(lengths[:, i])
        ax.plot(sorted_lengths, np.linspace(1 / len(lengths), 1, len(lengths)), label=role)
    ax.set(xscale="symlog", xlabel="Token count (symmetric log x scale)", ylabel="Cumulative fraction",
           title="Training-only token length distributions")
    for limit in MAX_LENGTHS:
        ax.axvline(limit, linestyle="--", color="gray", alpha=.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "token_lengths.png", dpi=160)
    plt.close(fig)

    for limit in MAX_LENGTHS:
        result = np.asarray(measured[limit])
        if (result[:, 3] > limit).any():
            raise AssertionError("Token budget exceeded")
        retained = fraction(result[:, :3], lengths[:, :3])
        gap = retained[:, 1] - retained[:, 2]
        statistics["limits"][str(limit)] = {
            "truncation_fraction": float((lengths[:, 3] > limit).mean()),
            "rows_dropping_turns": int((result[:, 4] > 0).sum()),
            "max_encoded_length": int(result[:, 3].max()),
            "retention": {role: summarize_retention(retained[:, i]) for i, role in enumerate(ROLES)},
            "mean_a_minus_b_retention": float(gap.mean()),
            "mean_absolute_a_b_retention_gap": float(np.abs(gap).mean()),
            "swap_equivariant_rows": len(result),
        }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, limit in zip(axes, MAX_LENGTHS):
        x = np.arange(5)
        for role_index, role in enumerate(ROLES):
            bins = statistics["limits"][str(limit)]["retention"][role]["fractions_in_bins"]
            ax.bar(x + (role_index - 1) * .24, list(bins.values()), width=.24, label=role)
        ax.set(title=f"Maximum {limit} tokens", xlabel="Original content tokens retained",
               ylabel="Fraction of training comparisons",
               xticks=x, xticklabels=["0–<25%", "25–<50%", "50–<75%", "75–<100%", "100%"])
        ax.tick_params(axis="x", labelrotation=20)
        ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "token_retention.png", dpi=160)
    plt.close(fig)
    (reports / "transformer_data_stats.json").write_text(
        json.dumps(statistics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(statistics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/deberta-v3-small"))
    parser.add_argument("--train", type=Path, default=Path("data/splits/train.jsonl.gz"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    run(args.checkpoint, args.train, args.reports)
