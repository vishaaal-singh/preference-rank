"""Report a completed budget comparison using only existing development results."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .stage_deberta import digest
from .train_transformer import metrics


def run(args):
    result = json.loads((args.artifacts / "metrics.json").read_bytes())
    baseline = json.loads(args.baseline.read_bytes())
    assert result["next"] == result["updates"] + result["skipped"] == 5748
    assert result["examples"] == 91954
    assert digest(args.dev) == result["config"]["dev_sha256"]
    assert result["initial_state_sha256"] == baseline["initial_state_sha256"]
    prediction_file = args.artifacts / "development_predictions.jsonl"
    assert digest(prediction_file) == result["artifact_sha256"]["development_predictions.jsonl"]
    predictions = [json.loads(line) for line in prediction_file.read_text().splitlines()]
    with gzip.open(args.dev, "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    assert len(predictions) == len(records) == 4022
    assert all(p["id"] == r["audit"]["id"] and p["label"] == r["target"] for p, r in zip(predictions, records))
    verified = metrics([p["label"] for p in predictions], [p["probabilities"] for p in predictions])
    for name in ("log_loss", "accuracy", "macro_f1"):
        assert abs(verified[name] - result["development"][-1][name]) < 1e-10
    result["independent_development_verification"] = {"rows": len(records), "matched": True}
    one, two = baseline["development"][-1], result["development"][-1]
    improvement = one["log_loss"] - two["log_loss"]
    chosen = result["selected_budget"]
    execution = json.loads(args.execution.read_bytes())
    result["execution"] = execution
    result["baseline_comparison"] = {"log_loss_improvement": improvement,
                                     "target": result["config"]["development_target"],
                                     "selected_budget": chosen}
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "transformer_two_epoch_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Controlled transformer training-budget comparison", "",
             "Completed using the approved V100 fallback. Both budgets start from the same saved initial checkpoint and use the same training and development data. The first epoch permutation is identical. The two-epoch experiment uses a second deterministic permutation and a complete 575-update warmup and linear decay schedule.",
             "",
             "| Model or budget | Development log loss | Accuracy | Macro F1 |",
             "|---|---:|---:|---:|",
             "| M3 enhanced LR | 1.041027 | 46.69% | 0.4582 |",
             f"| One epoch, A100 | {one['log_loss']:.6f} | {one['accuracy']:.2%} | {one['macro_f1']:.4f} |",
             f"| Two epochs, V100 | {two['log_loss']:.6f} | {two['accuracy']:.2%} | {two['macro_f1']:.4f} |",
             "",
             f"Measured log-loss improvement {improvement:.6f}. Predefined target {result['config']['development_target']:.6f}. Selected budget: {chosen} epoch(s).",
             "The budget comparison also changes the GPU and software stack due to scheduler availability. It cannot isolate the causal effect of epoch count or hardware. The one-epoch checkpoint remains available. The selected budget must be used consistently for the eventual standard and response-swap augmented pair, with comparable hardware wherever possible.",
             "",
             "## Learning trajectory", "",
             "| Updates | Development loss | Accuracy | Macro F1 | Predicted A/B/tie |",
             "|---:|---:|---:|---:|---|"]
    for d in result["development"]:
        lines.append(f"| {d['step']} | {d['log_loss']:.6f} | {d['accuracy']:.2%} | {d['macro_f1']:.4f} | {d['predicted_counts']} |")
    lines += ["", "## Execution and reproducibility", "",
              f"- Examples {result['examples']:,}; successful updates {result['updates']:,}; skipped updates {result['skipped']}; nonpadding tokens {result['tokens']:,}.",
              f"- Mean training loss {result['training_loss']:.6f}; training/evaluation interval throughput {result['examples_per_second']:.2f} examples/s.",
              f"- GPU {result['gpu']['model']}; peak allocated/reserved memory {result['peak_allocated_gib']:.3f}/{result['peak_reserved_gib']:.3f} GiB.",
              f"- PBS total allocated wall time {execution['total_wall_seconds']} seconds ({execution['total_wall_seconds']/3600:.4f} GPU-hours).",
              f"- Final confusion matrix: {two['confusion']}.",
              "- Verified the final checkpoint reload state and independently recomputed all three development metrics using the 4,022 prediction rows and matching IDs/labels.",
              "- Actual software versions, deterministic order hashes, checkpoint checksums and scheduler details are in the aggregate JSON. Raw records, predictions and checkpoints remain private.",
              "",
              "No calibration, test evaluation, augmented model training or deployment was performed."]
    (args.report / "transformer_two_epoch_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figures = args.report / "figures/transformer_two_epoch"
    figures.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    for model, label in ((baseline, "one epoch (A100)"), (result, "two epochs (V100)")):
        ax.plot([d["step"] for d in model["development"]], [d["log_loss"] for d in model["development"]],
                marker="o", label=label)
    ax.axhline(result["config"]["development_target"], color="gray", linestyle="--", label="decision threshold")
    ax.set(xlabel="Update opportunities", ylabel="Development log loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "budget_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("artifacts", "baseline", "dev", "execution", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
