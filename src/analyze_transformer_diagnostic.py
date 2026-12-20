"""Development-only comparison of the saved transformer and classical baseline."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data/splits/development_validation.jsonl.gz"
ARTIFACTS = ROOT / "models/transformer-standard"
REPORT = ROOT / "reports"
FIGURES = REPORT / "figures/transformer_diagnostic"


def rows():
    with gzip.open(DEV, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def classical():
    import joblib
    from .features import extract_documents, response_lengths, vectorize
    from .train_baseline import text_and_numeric
    from .evaluate import predict_ordered
    data = rows()
    model = ROOT / "models/baseline"
    vectorizer = joblib.load(model / "vectorizer.joblib")
    vectors = vectorize(vectorizer, [extract_documents(row) for row in data])
    features = text_and_numeric(vectors, [response_lengths(row) for row in data],
                                joblib.load(model / "scaler.joblib"))
    probabilities = predict_ordered(joblib.load(model / "m3_classifier.joblib"), features)
    np.save(ARTIFACTS / "diagnostic_m3.npy", probabilities)
    import sklearn, platform
    (ARTIFACTS / "diagnostic_m3_versions.json").write_text(json.dumps({"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__, "joblib": joblib.__version__}))


def quantiles(values):
    return dict(zip(("min", "p25", "median", "p75", "p95", "max"),
                    np.quantile(values, [0, .25, .5, .75, .95, 1]).tolist()))


def analyze():
    from .transformer_data import BalancedTokenizer, load_tokenizer, extract_turns, collate_examples
    from .train_transformer import metrics
    from .stage_deberta import digest
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = rows()
    baseline = json.loads((ARTIFACTS / "metrics.json").read_bytes())
    assert digest(DEV) == baseline["config"]["dev_sha256"]
    predictions = [json.loads(x) for x in (ARTIFACTS / "development_predictions.jsonl").read_text().splitlines()]
    assert len(data) == len(predictions) == 4022
    assert all(r["audit"]["id"] == p["id"] and r["target"] == p["label"]
               for r, p in zip(data, predictions))
    y = np.array([r["target"] for r in data])
    p = np.array([r["probabilities"] for r in predictions])
    q = np.load(ARTIFACTS / "diagnostic_m3.npy")
    assert q.shape == p.shape
    tokenizer = load_tokenizer(ROOT / "models/deberta-v3-small")
    pipeline = BalancedTokenizer(tokenizer)
    retention, truncated, turns, lengths = [], [], [], []
    for start in range(0, len(data), 128):
        for sample in pipeline.tokenize_batch(data[start:start + 128]):
            e = pipeline.encode(sample, 512)
            original = sum(e.original_counts[1:])
            retention.append(sum(e.retained_counts[1:]) / original if original else 1.)
            truncated.append(e.full_length > 512)
            turns.append(len(sample.turns))
            lengths.append(e.original_counts[1:])
    ret = np.array(retention)
    trunc = np.array(truncated)
    turns = np.array(turns)
    lengths = np.array(lengths)
    difference = lengths[:, 0] - lengths[:, 1]
    ratio = np.abs(difference) / np.maximum(lengths.sum(1), 1)
    groups = {
        "no truncation": ~trunc, "truncated": trunc,
        "retention 100%": ret == 1, "retention 75–<100%": (ret >= .75) & (ret < 1),
        "retention 50–<75%": (ret >= .5) & (ret < .75), "retention <50%": ret < .5,
        "single turn": turns == 1, "multi turn": turns > 1,
        "actual A": y == 0, "actual B": y == 1, "actual tie": y == 2,
        "A longer": difference > 0, "B longer": difference < 0, "equal token length": difference == 0,
        "similar lengths (relative gap <=0.1)": ratio <= .1,
        "moderate length gap (0.1–0.5)": (ratio > .1) & (ratio < .5),
        "strong length gap (>=0.5)": ratio >= .5,
    }
    subgroups = {}
    for name, mask in groups.items():
        if not mask.any():
            subgroups[name] = {"count": 0}
            continue
        a, b = metrics(y[mask], p[mask]), metrics(y[mask], q[mask])
        subgroups[name] = {"count": int(mask.sum()), "deberta": a, "m3": b,
                           "gap": {k: a[k] - b[k] for k in ("log_loss", "accuracy", "macro_f1")},
                           "all_classes_present": len(set(y[mask])) == 3}
    loss = -np.log(p[np.arange(len(y)), y])
    loss_m3 = -np.log(q[np.arange(len(y)), y])
    entropy = -(p * np.log(np.clip(p, 1e-15, 1))).sum(1)
    confidence = p.max(1)
    # Keep example identifiers and raw text private. Provide only structural features of worst rows.
    hardest = [{"label": int(y[i]), "probabilities": p[i].tolist(), "loss": float(loss[i]),
                "m3_loss": float(loss_m3[i]), "response_retention": float(ret[i]),
                "turns": int(turns[i]), "response_tokens": lengths[i].tolist()}
               for i in np.argsort(loss)[-10:][::-1]]
    history = baseline["history"]
    norms = np.array([x["gradient_norm"] for x in history])
    train_loss = np.array([x["loss"] for x in history])
    weights = np.array([x["examples"] for x in history])
    quarters = [{"weighted_loss": float(np.average(train_loss[indices], weights=weights[indices])),
                 "gradient_norm": quantiles(norms[indices])}
                for indices in np.array_split(np.arange(len(history)), 4)]
    training_samples = []
    encoded_samples = []
    train = ROOT / "data/splits/train.jsonl.gz"
    assert digest(train) == baseline["config"]["train_sha256"]
    with gzip.open(train, "rt", encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if index not in (0, 42, 128, 512, 1024):
                continue
            row = json.loads(line)
            raw, label = extract_turns(row)
            sample = pipeline.tokenize(row)
            encoded = pipeline.encode(sample, 512)
            assert label == encoded.label
            assert encoded.input_ids[0] == tokenizer.cls_token_id and encoded.input_ids[-1] == tokenizer.sep_token_id
            assert all(len(turn) == 3 for turn in sample.turns)
            encoded_samples.append(encoded)
            # Independently reconstruct the untruncated token order and verify it when it fits.
            body = []
            for turn in sample.turns:
                for role, content in enumerate(turn):
                    if body:
                        body.append(tokenizer.sep_token_id)
                    body.extend(pipeline.headers[role])
                    body.extend(content)
            full_ids = tuple(tokenizer.build_inputs_with_special_tokens(body))
            assert len(full_ids) == encoded.full_length
            if encoded.full_length <= 512:
                assert full_ids == encoded.input_ids
            training_samples.append({"row_index": index, "turns": len(raw), "label": label,
                                     "role_character_counts": [sum(len(t[r]) for t in raw) for r in range(3)],
                                     "original_tokens": encoded.original_counts,
                                     "retained_tokens": encoded.retained_counts,
                                     "encoded_tokens": len(encoded.input_ids),
                                     "separator_count": encoded.input_ids.count(tokenizer.sep_token_id)})
            if index == 1024:
                break
    batch = collate_examples(encoded_samples, tokenizer)
    assert batch["attention_mask"].sum(1).tolist() == [len(e.input_ids) for e in encoded_samples]
    assert batch["labels"].tolist() == [e.label for e in encoded_samples]
    import platform, torch, transformers, sklearn
    result = {"classical_versions": json.loads((ARTIFACTS / "diagnostic_m3_versions.json").read_bytes()), "analysis_versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__}, "actual_sample_padding_and_labels_match": True, "overall": {"deberta": metrics(y, p), "m3": metrics(y, q)},
              "mean_probabilities": p.mean(0).tolist(), "confidence": quantiles(confidence),
              "entropy": quantiles(entropy), "per_example_loss": quantiles(loss),
              "highest_loss_structures": hardest, "subgroups": subgroups,
              "gradient_norm": quantiles(norms), "clipping_fraction": float((norms > 1).mean()),
              "zero_gradient_count": int((norms == 0).sum()), "quarter_history": quarters,
              "checkpoint_metrics": baseline["development"], "training_sample_structure": training_samples,
              "retention_definition": "sum retained A+B content tokens / sum original A+B content tokens; zero denominator defined as 1",
              "length_gap_definition": "absolute A-B original response tokens divided by total response tokens",
              "artifact_sha256": {"development": digest(DEV), "predictions": digest(ARTIFACTS / "development_predictions.jsonl"),
                                  "m3_classifier": digest(ROOT / "models/baseline/m3_classifier.joblib")}}
    FIGURES.mkdir(parents=True, exist_ok=True)
    for filename, values, label in [("gradient_norm", norms, "Pre-clip gradient norm"),
                                     ("confidence", confidence, "Maximum predicted probability")]:
        fig, ax = plt.subplots()
        ax.hist(values, bins=35)
        ax.set(xlabel=label, ylabel="Count")
        fig.tight_layout()
        fig.savefig(FIGURES / (filename + ".png"), dpi=150)
        plt.close(fig)
    names = [name for name in subgroups if subgroups[name]["count"] and name.startswith("retention")]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(names))
    for offset, model in [(-.18, "deberta"), (.18, "m3")]:
        ax.bar(x + offset, [subgroups[n][model]["log_loss"] for n in names], .36, label=model)
    ax.set_xticks(x, [n.replace("retention ", "") for n in names])
    ax.set(ylabel="Development log loss", xlabel="Combined response retention")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "retention_subgroups.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots()
    for name, values in zip(("A wins", "B wins", "Tie"), np.array([d["predicted_counts"] for d in baseline["development"]]).T):
        ax.plot([d["step"] for d in baseline["development"]], values, marker="o", label=name)
    ax.set(xlabel="Optimizer update", ylabel="Predicted count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "checkpoint_classes.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot(np.arange(100, len(history)+1), np.convolve(train_loss, np.ones(100)/100, mode="valid"))
    ax.set(xlabel="Optimizer update", ylabel="100-update mean training loss")
    fig.tight_layout()
    fig.savefig(FIGURES / "rolling_loss.png", dpi=150)
    plt.close(fig)
    (ARTIFACTS / "diagnostic_development.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("classical", "development"))
    args = parser.parse_args()
    {"classical": classical, "development": analyze}[args.phase]()

