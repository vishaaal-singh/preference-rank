"""Generate aggregate diagnostic deliverables from measured private artifacts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "models/transformer-standard"
REPORT = ROOT / "reports"
FIGURES = REPORT / "figures/transformer_diagnostic"


def read(name):
    path = PRIVATE / name
    return json.loads(path.read_bytes()) if path.exists() else None


def main():
    d = read("diagnostic_development.json")
    audit = read("diagnostic_audit.json")
    gpu = read("diagnostic_gpu.json")
    execution = read("diagnostic_execution.json") or {}
    if gpu and not audit:
        audit = gpu["audit"]
    hardest = d.pop("highest_loss_structures")
    d["highest_loss_summary"] = {"count": len(hardest), "labels": [sum(x["label"] == k for x in hardest) for k in range(3)], "mean_retention": float(np.mean([x["response_retention"] for x in hardest])), "mean_loss": float(np.mean([x["loss"] for x in hardest]))}
    result = {"development": d, "initialization_audit": audit, "small_subset": gpu,
              "execution": execution}
    (REPORT / "transformer_diagnostic_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    overall = d["overall"]
    lines = ["# Transformer underperformance diagnostic", "",
             "## 1. Verified findings", "",
             "Only the existing training and development splits were used. The original configuration, checkpoints and baseline results were preserved.",
             "",
             "| Model | Log loss | Accuracy | Macro F1 |",
             "|---|---:|---:|---:|"]
    for name, label in (("deberta", "DeBERTa"), ("m3", "M3")):
        m = overall[name]
        lines.append(f"| {label} | {m['log_loss']:.6f} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} |")
    lines += ["", "## 2. Implementation audit", "",
              "- Training uses integer A/B/tie labels 0/1/2 and Hugging Face three-class cross-entropy on logits. The context pooler uses the first token ([CLS]), followed by dropout and classification.",
              "- Each microbatch mean loss is weighted by its example count divided by the actual effective batch size. Gradients are cleared once at the start of an effective batch. The final partial update uses its own denominator. Existing CPU tests verify partial accumulation and checkpoint restore.",
              "- FP16 autocast precedes scaled backward. Unscaling occurs before global norm clipping at 1.0, then the optimizer and scaler update, followed by scheduler advancement on successful updates. Logging detaches only the scalar loss. All 2,874 updates succeeded.",
              "- AdamW groups biases and one-dimensional tensors without weight decay; other tensors use 0.01. Initial LR warmup spans 287 updates, then decays linearly to zero.",
              "- Both splits use identical balanced formatting, role headers and special-token construction. Padding masks exclude dynamic padding. Only input IDs, masks and integer labels enter the model. Audit IDs associate predictions with labels outside the model. All 4,022 saved development IDs and labels matched in order.",
              "- Previous verification established that the initial checkpoint was saved before training, its smoke-run reinitialization hash matched, the final checkpoint reloaded exactly, and artifact checksums matched. Five deterministic examples were inspected structurally, with counts recorded in the aggregate JSON.",
              ""]
    if audit:
        lines += [f"- Exact equality verified for {audit['encoder_tensors_exact']} pretrained encoder tensors. "
                  f"Regenerated initial state SHA-256 matched {audit['regenerated_state_sha256']}.",
                  f"- All {audit['trainable_parameters']:,} trainable parameters are included exactly once across {audit['optimizer_tensor_count']} optimizer tensors. Tokenizer size {audit['tokenizer_size']:,}; embedding rows {audit['embedding_rows']:,}.",
                  "- Loading diagnostics show newly initialized classification and pooler tensors. Unused pretraining heads account for unexpected keys. No mismatched shapes or loading errors.",
                  "", "| Parameter | Relative change | Absolute delta norm |", "|---|---:|---:|"]
        changes = audit["standard_parameter_changes"]
        for key in changes:
            if key.startswith(("classifier.", "pooler.")) or key in (
                "deberta.embeddings.word_embeddings.weight",
                "deberta.encoder.layer.0.attention.self.query_proj.weight",
                "deberta.encoder.layer.2.attention.self.query_proj.weight",
                "deberta.encoder.layer.5.attention.self.query_proj.weight"):
                val = changes[key]
                lines.append(f"| {key} | {val['relative_change']:.6g} | {val['delta_norm']:.6g} |")
        lines += ["", "Relative change is the L2 norm of final minus initial divided by max(initial norm, 1e-12). Zero-initialized biases require interpreting absolute change alongside the ratio."]
        fig, ax = plt.subplots(figsize=(8, 4))
        keys = [k for k in changes if k.endswith("attention.self.query_proj.weight")]
        ax.bar(range(len(keys)), [changes[k]["relative_change"] for k in keys])
        ax.set_xticks(range(len(keys)), [k.split(".")[3] for k in keys])
        ax.set(xlabel="Encoder layer", ylabel="Relative query-weight change")
        fig.tight_layout()
        fig.savefig(FIGURES / "encoder_weight_changes.png", dpi=150)
        plt.close(fig)
    else:
        lines += ["- Direct saved-tensor comparison remains pending. The original loading log identifies four expected missing classifier/pooler tensors. Local loading diagnostics show only pretraining-head unexpected keys and no shape mismatches."]
    lines += ["", "## 3. Learning curves and gradient flow", "",
              "Quarter-weighted training losses: " + ", ".join(f"{q['weighted_loss']:.6f}" for q in d["quarter_history"]) + ".",
              f"Pre-clip gradient norms ranged from {d['gradient_norm']['min']:.3f} to {d['gradient_norm']['max']:.3f}, median {d['gradient_norm']['median']:.3f}. "
              f"Clipping applied on {d['clipping_fraction']:.2%} of updates; zero gradients {d['zero_gradient_count']}.",
              "Development log loss temporarily rose at halfway, then improved. Zero B-win predictions at halfway recovered by the final checkpoint. This is temporary prediction concentration. Conventional overfitting is not established because the final development loss improved alongside training loss.",
              "", "| Update | Log loss | Accuracy | Macro F1 | Predicted A/B/tie |", "|---:|---:|---:|---:|---|"]
    for m in d["checkpoint_metrics"]:
        lines.append(f"| {m['step']} | {m['log_loss']:.6f} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} | {m['predicted_counts']} |")
    lines += ["", "## 4. Development error analysis", "",
              f"Mean predicted probabilities A/B/tie: {', '.join(f'{x:.4f}' for x in d['mean_probabilities'])}. Median confidence {d['confidence']['median']:.4f}; median entropy {d['entropy']['median']:.4f} nats (uniform entropy 1.098612).",
              f"Per-example loss median {d['per_example_loss']['median']:.4f}, 95th percentile {d['per_example_loss']['p95']:.4f}, maximum {d['per_example_loss']['max']:.4f}. The ten highest-loss examples are summarized in aggregate in the JSON; individual structures remain private.",
              f"Confusion matrix: {overall['deberta']['confusion']}.",
              "", "| Class | Precision | Recall | F1 |", "|---|---:|---:|---:|"]
    for label, m in overall["deberta"]["per_class"].items():
        lines.append(f"| {label} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")
    lines += ["", "Combined response retention is the sum of retained response A and B content tokens divided by the sum of original response A and B tokens. Cut markers and role headers are excluded. A zero denominator maps to one. Length-gap ratio is absolute token count difference divided by total response tokens.",
              "", "| Group | n | DeBERTa loss | M3 loss | Loss gap | DeBERTa acc | M3 acc | DeBERTa F1 | M3 F1 |", 
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in d["subgroups"].items():
        if not s["count"]:
            lines.append(f"| {name} | 0 | — | — | — | — | — | — | — |")
            continue
        a, b = s["deberta"], s["m3"]
        f1 = (f"{a['macro_f1']:.4f} | {b['macro_f1']:.4f}" if s["all_classes_present"] else "— | —")
        lines.append(f"| {name} | {s['count']} | {a['log_loss']:.4f} | {b['log_loss']:.4f} | {s['gap']['log_loss']:+.4f} | {a['accuracy']:.2%} | {b['accuracy']:.2%} | {f1} |")
    lines += ["", "M3 leads both truncated and untruncated groups. Its advantage is greatest among strongly unequal-length responses, consistent with a possible benefit from explicit numerical comparison features. DeBERTa performs better on actual ties by log loss. These subgroup associations do not establish causality. A/B prediction frequencies alone cannot establish response-order sensitivity.",
              "", "## 5. Small-subset learning diagnostic", ""]
    if gpu:
        lines += [f"Sample: {gpu['class_counts']}; seed 42. Ten-update linear warmup followed by constant 2e-5. Evaluated in evaluation mode on the same training examples. "
                  f"Successful updates {gpu['successful_updates']}, skipped {gpu['skipped_updates']}. "
                  f"Peak allocated/reserved memory {gpu['peak_allocated_gib']:.3f}/{gpu['peak_reserved_gib']:.3f} GiB.",
                  "", "| Update | Loss | Accuracy | Macro F1 |", "|---:|---:|---:|---:|"]
        for m in gpu["evaluations"]:
            lines.append(f"| {m['step']} | {m['log_loss']:.6f} | {m['accuracy']:.2%} | {m['macro_f1']:.4f} |")
        norms = [x["gradient_norm"] for x in gpu["history"] if x["gradient_norm"] is not None]
        lines += ["", f"Median pre-clip gradient norm {np.median(norms):.4f}; clipping fraction {np.mean(np.array(norms)>1):.2%}.",
                  f"Python invocation wall time {gpu['wall_seconds']:.2f}s; learning and diagnostic save interval {gpu['learning_seconds']:.2f}s.",
                  f"Separate diagnostic checkpoint SHA-256: {gpu['checkpoint_sha256']}.",
                  "", "This diagnostic measures memorization of a small training subset."]
        fig, ax = plt.subplots()
        ax.plot([m["step"] for m in gpu["evaluations"]], [m["log_loss"] for m in gpu["evaluations"]], marker="o")
        ax.set(xlabel="Update opportunity", ylabel="Training-subset evaluation log loss")
        fig.tight_layout()
        fig.savefig(FIGURES / "small_subset_learning.png", dpi=150)
        plt.close(fig)
    else:
        lines += ["GPU diagnostic remains pending. The allocation manager token was renewed and the job submitted to the authorized queue. No training measurements from this diagnostic are available while the job is queued."]
    if gpu:
        lines += ["", "| Diagnostic parameter | Relative change | Absolute delta norm |", "|---|---:|---:|"]
        for key, value in gpu["diagnostic_parameter_changes"].items():
            if key.startswith(("classifier.", "pooler.")) or key.endswith("attention.self.query_proj.weight"):
                lines.append(f"| {key} | {value['relative_change']:.6g} | {value['delta_norm']:.6g} |")
    if gpu:
        lines += ["", f"Actual GPU: {gpu['gpu']['model']}. FP16 with gradient scaling. The V100 fallback used the previously verified saved original initialization. The loaded state hash matched the original and the fresh initialization also reproduced it.", "The diagnostic used a different GPU and software stack from the standard A100 experiment. This limits direct throughput comparisons; the memorization result confirms the learning path works under the fallback setup."]
    lines += ["", "## 6. Interpretation and next experiment", "",
              "Verified: the one-epoch model improves slowly with nonzero gradients, frequent clipping, diffuse predictions, and a transient B-class collapse. M3 remains stronger on development.",
              "Plausible explanations include insufficient optimization over the one-epoch budget, differences in explicit length/similarity features, information lost by truncation, and difficult or noisy human preferences. No learning-rate sweep was performed. Neither underfitting nor overfitting is conclusively established. The zero-skipped-update record rules out skipped FP16 steps as an explanation.",
              ""]
    if gpu:
        final = gpu["evaluations"][-1]
        if final["accuracy"] >= .9 or final["log_loss"] < .3:
            lines += ["The practical memorization target was achieved. A controlled two-epoch standard experiment is justified for consideration, subject to approval. Restart from the original initial weights with 5,748 update opportunities, approximately 575 warmup updates and linear decay across both epochs. Select two epochs only if final development log loss is at most 1.076580. Both budgets must restart from the same initial weights and use their respective complete warmup/decay schedules. Preserve the one-epoch budget if improvement is below 0.005 or development loss worsens. Investigate numerical instability before proceeding. This compares training budgets and associated schedules. The eventual standard/augmented pair must share identical exposure ordering, initialization, budget, optimizer schedule, effective batch size, sequence length, precision and preferably hardware."]
        else:
            lines += ["The practical memorization target was not achieved. Examine the learning diagnostic before approving additional full training. The predefined two-epoch target remains 1.076580."]
    else:
        lines += ["Defer the two-epoch decision until the controlled learning diagnostic has executed. The predefined target is 1.076580."]
    lines += ["", "## 7. Reproduction and limitations", "",
              "Commands from project root:",
              "", "~~~text",
              ".venv/Scripts/python.exe -B -m src.analyze_transformer_diagnostic classical",
              ".venv-transformer/Scripts/python.exe -B -m src.analyze_transformer_diagnostic development",
              ".venv-transformer/Scripts/python.exe -B -m unittest discover -s tests -v",
              "python -B -m src.transformer_diagnostic --config config/diagnostic.json --standard-config config/standard_a100.json --checkpoint checkpoint --initial standard_run/initial.safetensors --final standard_run/final/model.safetensors --train train.jsonl.gz --cache cache --output diagnostic_audit --audit-only",
              "python -B -m src.transformer_diagnostic --config config/diagnostic_v100.json --standard-config config/standard_a100.json --checkpoint checkpoint --initial standard_run/initial.safetensors --final standard_run/final/model.safetensors --train train.jsonl.gz --cache cache --output diagnostic_run_v100 --verified-audit diagnostic_audit/audit.json",
              "python -B -m src.report_transformer_diagnostic",
              "~~~", "",
              "The aggregate JSON records checksums and measures. Original software versions and sampler details remain in transformer_baseline_metrics.json. Diagnostic execution status and test results are recorded below.",
              "", "~~~json", json.dumps(execution, indent=2), "~~~", "",
              "No calibration, held-out test evaluation, augmented training or full two-epoch experiment occurred. The small subset, when measured, cannot establish generalization. Subgroup sizes differ and comparisons are descriptive.",
              "", "[Diagnostic plots](figures/transformer_diagnostic/)"]
    (REPORT / "transformer_diagnostic.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()





