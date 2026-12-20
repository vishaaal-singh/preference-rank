"""Run the fixed PreferenceRank classical baseline experiment."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import platform
import statistics
from time import perf_counter
import warnings
import zlib

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .evaluate import NAMES, evaluate, predict_ordered
from .features import extract_documents, fit_vectorizer, numeric_matrix, response_lengths, text_matrix, vectorize
from .split_dataset import file_hash, load_comparisons, read_lines

C_VALUES = (0.1, 1.0, 10.0)
SEED = 42
BATCH = 128


def validation_partitions(directory):
    """Only open the parent validation rows and verify against the original manifest."""
    manifest_path = directory / "manifest.json"
    original = json.loads(manifest_path.read_bytes())
    validation = directory / "validation.jsonl.gz"
    source_hash = file_hash(validation)
    if source_hash != original["output_sha256"][validation.name]:
        raise ValueError("Parent validation checksum differs")
    rows = load_comparisons(validation)
    parent = {item["source_id"]: item for item in original["assignments"]}
    if len(parent) != len(original["assignments"]):
        raise ValueError("Repeated IDs in the original manifest")
    if {row.source_id for row in rows} != {key for key, item in parent.items()
                                           if item["split"] == "validation"}:
        raise ValueError("Parent validation IDs differ")
    external_groups = {item["group_id"] for item in parent.values() if item["split"] != "validation"}
    if any(parent[row.source_id]["group_id"] != row.group or row.group in external_groups for row in rows):
        raise ValueError("Parent validation group isolation failed")

    labels = [row.target for row in rows]
    groups = [row.group for row in rows]
    folds = np.full(len(rows), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    for fold, (_, indices) in enumerate(splitter.split(range(len(rows)), labels, groups)):
        if (folds[indices] != -1).any():
            raise ValueError("Validation row assigned twice")
        folds[indices] = fold
    if set(folds) != set(range(10)):
        raise ValueError("Incomplete validation folds")
    development = [row for row, fold in zip(rows, folds) if fold < 7]
    calibration = [row for row, fold in zip(rows, folds) if fold >= 7]
    for field in ("source_id", "group", "fingerprint"):
        if {getattr(row, field) for row in development} & {getattr(row, field) for row in calibration}:
            raise ValueError(f"Validation partitions overlap on {field}")

    names = ("development_validation", "calibration_validation")
    checksums = {}
    # These streams copy rows directly; calibration records never enter the feature loader.
    with (directory / (names[0] + ".jsonl.gz")).open("wb") as dev_file, \
         (directory / (names[1] + ".jsonl.gz")).open("wb") as cal_file, \
         gzip.GzipFile(filename="", fileobj=dev_file, mode="wb", mtime=0, compresslevel=5) as dev, \
         gzip.GzipFile(filename="", fileobj=cal_file, mode="wb", mtime=0, compresslevel=5) as cal:
        for line, fold in zip(read_lines(validation), folds, strict=True):
            (dev if fold < 7 else cal).write(line)
    for name in names:
        path = directory / (name + ".jsonl.gz")
        checksums[path.name] = file_hash(path)
    info = {
        "source_sha256": source_hash, "parent_manifest_sha256": file_hash(manifest_path),
        "seed": SEED, "algorithm": "StratifiedGroupKFold", "shuffle": True,
        "scikit_learn": sklearn.__version__,
        "fold_to_split": [names[0]] * 7 + [names[1]] * 3,
        "output_sha256": checksums,
        "assignments": [{"source_id": row.source_id, "fold": int(fold),
                         "split": names[int(fold >= 7)]} for row, fold in zip(rows, folds)],
    }
    (directory / "baseline_validation_manifest.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    return {
        name: {"rows": len(part), "groups": len({row.group for row in part}),
               "counts": [Counter(row.target for row in part)[i] for i in range(3)]}
        for name, part in zip(names, (development, calibration))
    }


def load_inputs(path):
    documents, lengths, labels = [], [], []
    for line in read_lines(path):
        record = json.loads(line)
        documents.append(extract_documents(record))
        lengths.append(response_lengths(record))
        labels.append(record["target"])
    return documents, lengths, np.asarray(labels)


def feature_stats(matrix):
    return {
        "shape": list(matrix.shape), "nnz": matrix.nnz,
        "density": matrix.nnz / math.prod(matrix.shape),
        "storage_mib": (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / 2**20,
    }


def measure_latency(predict):
    predict()
    times = []
    for _ in range(30):
        start = perf_counter()
        predict()
        times.append((perf_counter() - start) * 1000)
    return {"batch_rows": BATCH, "repetitions": len(times),
            "median_batch_ms": statistics.median(times), "p95_batch_ms": float(np.percentile(times, 95))}


def text_and_numeric(vectors, lengths, scaler=None):
    text = text_matrix(*vectors)
    if scaler is None:
        return text
    numerical = scaler.transform(numeric_matrix(*vectors, lengths))
    return sparse.hstack((text, sparse.csr_matrix(numerical)), format="csr")


def fit_search(train, train_labels, development, labels):
    results = []
    best, best_loss = None, math.inf
    for c in C_VALUES:
        model = LogisticRegression(solver="lbfgs", l1_ratio=0, max_iter=500, C=c, random_state=SEED)
        start = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train, train_labels)
        elapsed = perf_counter() - start
        metrics = evaluate(labels, predict_ordered(model, development))
        result = {
            "C": c, "iterations": model.n_iter_.tolist(), "fit_seconds": elapsed,
            "warnings": [str(w.message) for w in caught], "log_loss": metrics["log_loss"],
        }
        print(json.dumps(result), flush=True)
        results.append(result)
        if metrics["log_loss"] < best_loss:
            best, best_loss = model, metrics["log_loss"]
    return best, results


def write_figures(models, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, metrics in models.items():
        fig, ax = plt.subplots(figsize=(5, 4))
        values = np.asarray(metrics["confusion"])
        image = ax.imshow(values, cmap="Blues", vmin=0)
        for i, j in np.ndindex(values.shape):
            ax.text(j, i, f"{values[i, j]:,}", ha="center", va="center",
                    color="white" if values[i, j] > values.max() * .55 else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=NAMES, yticklabels=NAMES,
               xlabel="Predicted class", ylabel="Observed class", title=f"{name} development confusion matrix")
        fig.colorbar(image, ax=ax, label="Comparisons")
        fig.tight_layout()
        fig.savefig(directory / f"{name.lower()}_confusion.png", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, key, title in zip(axes, ("log_loss", "accuracy", "macro_f1"),
                             ("Log loss (lower is better)", "Accuracy", "Macro F1")):
        bars = ax.bar(list(models), [m[key] for m in models.values()], color="#176d82")
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
        ax.set_title(title)
        ax.set_ylim(0, max(bar.get_height() for bar in bars) * 1.18)
    fig.tight_layout()
    fig.savefig(directory / "model_comparison.png", dpi=150)
    plt.close(fig)


def run():
    splits = Path("data/splits")
    partitions = validation_partitions(splits)
    train_path = splits / "train.jsonl.gz"
    parent = json.loads((splits / "manifest.json").read_bytes())
    if file_hash(train_path) != parent["output_sha256"][train_path.name]:
        raise ValueError("Training checksum differs from Phase 2")
    train_docs, train_lengths, train_labels = load_inputs(train_path)
    dev_docs, dev_lengths, labels = load_inputs(splits / "development_validation.jsonl.gz")
    priors = np.bincount(train_labels, minlength=3) / len(train_labels)
    models = {}
    for name, prior in (("M0", np.full(3, 1 / 3)), ("M1", priors)):
        models[name] = evaluate(labels, np.tile(prior, (len(labels), 1)))
        models[name]["latency"] = measure_latency(lambda: np.tile(prior, (BATCH, 1)))
    if not math.isclose(models["M0"]["log_loss"], math.log(3), abs_tol=1e-12, rel_tol=0):
        raise ValueError("Uniform baseline log loss differs from ln(3)")

    print("Fitting shared vectorizer on training documents", flush=True)
    start = perf_counter()
    vectorizer = fit_vectorizer(train_docs)
    vectorizer_seconds = perf_counter() - start
    train_vectors, dev_vectors = vectorize(vectorizer, train_docs), vectorize(vectorizer, dev_docs)
    train_text, dev_text = text_matrix(*train_vectors), text_matrix(*dev_vectors)
    output = Path("models/baseline")
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, output / "vectorizer.joblib", compress=3)
    matrix_stats = {}
    scaler = None
    for name in ("M2", "M3"):
        print(f"Fitting {name} on {len(train_labels):,} rows", flush=True)
        training, development = train_text, dev_text
        scaler_seconds = 0.0
        if name == "M3":
            start = perf_counter()
            numerical = numeric_matrix(*train_vectors, train_lengths)
            scaler = StandardScaler().fit(numerical)
            scaler_seconds = perf_counter() - start
            training = sparse.hstack((train_text, sparse.csr_matrix(scaler.transform(numerical))), format="csr")
            dev_numeric = scaler.transform(numeric_matrix(*dev_vectors, dev_lengths))
            development = sparse.hstack((dev_text, sparse.csr_matrix(dev_numeric)), format="csr")
            joblib.dump(scaler, output / "scaler.joblib", compress=3)
        matrix_stats[name] = {"train": feature_stats(training), "development": feature_stats(development)}
        model, search = fit_search(training, train_labels, development, labels)
        predictions = predict_ordered(model, development)
        models[name] = evaluate(labels, predictions)
        models[name].update(selected_C=model.C, search=search, scaler_fit_seconds=scaler_seconds)
        model_path = output / f"{name.lower()}_classifier.joblib"
        joblib.dump(model, model_path, compress=3)
        loaded_vectorizer = joblib.load(output / "vectorizer.joblib")
        loaded_scaler = joblib.load(output / "scaler.joblib") if scaler is not None else None
        loaded_model = joblib.load(model_path)
        rebuilt = text_and_numeric(vectorize(loaded_vectorizer, dev_docs[:BATCH]),
                                   dev_lengths[:BATCH], loaded_scaler)
        np.testing.assert_allclose(predict_ordered(loaded_model, rebuilt), predictions[:BATCH], atol=1e-12)
        models[name]["latency"] = measure_latency(
            lambda: predict_ordered(model, text_and_numeric(
                vectorize(vectorizer, dev_docs[:BATCH]), dev_lengths[:BATCH], scaler))
        )

    report = {
        "models": models, "matrices": matrix_stats, "validation_partitions": partitions,
        "train_rows": len(train_labels), "train_priors": priors.tolist(),
        "test_rows_reserved": parent["statistics"]["test"]["rows"],
        "vocabulary_size": len(vectorizer.vocabulary_), "vectorizer_fit_seconds": vectorizer_seconds,
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                        "matplotlib": matplotlib.__version__, "joblib": joblib.__version__,
                        "zlib": zlib.ZLIB_RUNTIME_VERSION, "blas_thread_limit": 4},
    }
    write_figures(models, Path("reports/figures/baseline"))
    Path("reports/baseline_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
