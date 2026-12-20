"""Split preprocessed comparisons by prompt, preserving rows and labels."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import scipy
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from .conversations import candidate_turns
from .preprocessing import normalize_prompt, prepare_turns

SEED = 42
FOLD_SPLITS = ("train",) * 8 + ("validation", "test")
SPLITS = tuple(dict.fromkeys(FOLD_SPLITS))


class Comparison(NamedTuple):
    source_id: str
    target: int
    group: str
    fingerprint: str


def stable_hash(value) -> str:
    encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def comparison_fingerprint(prompt: list[str], a: list[str], b: list[str]) -> str:
    """Ignore side assignment while preserving turn order within each response."""
    return stable_hash([prompt, sorted((a, b))])


def validate_record(record) -> Comparison:
    if not isinstance(record, dict) or set(record) != {"features", "target", "audit"}:
        raise ValueError("Expected features, target, and audit sections")
    target, audit, features = (record[key] for key in ("target", "audit", "features"))
    if type(target) is not int or target not in (0, 1, 2):
        raise ValueError("Target must be an integer 0, 1, or 2")
    if not isinstance(audit, dict):
        raise ValueError("Expected an audit object")
    source_id, prompt = audit.get("id"), audit.get("normalized_prompt")
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("Expected a nonblank source ID")
    if not isinstance(prompt, list) or not prompt or not all(isinstance(t, str) for t in prompt):
        raise ValueError("Expected a nonempty normalized prompt array of strings")
    if normalize_prompt(prompt) != prompt:
        raise ValueError("Expected the existing normalized prompt to be canonical")
    if not isinstance(features, dict) or set(features) != {"candidate_a", "candidate_b"}:
        raise ValueError("Expected exactly candidate_a and candidate_b features")
    user_a, a = candidate_turns(features["candidate_a"], len(prompt))
    user_b, b = candidate_turns(features["candidate_b"], len(prompt))
    if user_a != user_b or normalize_prompt(user_a) != prepare_turns(prompt):
        raise ValueError("Candidate prompts disagree with each other or with audit metadata")
    return Comparison(source_id, target, stable_hash(prompt), comparison_fingerprint(prompt, a, b))


def read_lines(source: Path):
    with gzip.open(source, "rb") as stream:
        yield from stream


def load_comparisons(source: Path) -> list[Comparison]:
    comparisons = []
    for number, line in enumerate(read_lines(source), start=1):
        try:
            comparisons.append(validate_record(json.loads(line)))
        except (ValueError, RecursionError) as error:
            raise ValueError(f"Invalid processed record on line {number}: {error}") from error
    if not comparisons:
        raise ValueError("Processed dataset is empty")
    if len({row.source_id for row in comparisons}) != len(comparisons):
        raise ValueError("Source IDs must be unique")
    return comparisons


def assign_folds(rows: list[Comparison]) -> list[int]:
    labels = [row.target for row in rows]
    groups = [row.group for row in rows]
    if len(set(groups)) < 10 or any(labels.count(target) < 10 for target in range(3)):
        raise ValueError("Ten folds require at least ten groups and ten rows per class")
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    assignments = [-1] * len(rows)
    for fold, (_, indices) in enumerate(splitter.split(range(len(rows)), labels, groups)):
        for index in indices:
            if assignments[index] != -1:
                raise ValueError("Row assigned more than once")
            assignments[index] = fold
    return assignments


def verify_isolation(rows: list[Comparison], folds: list[int]) -> None:
    if len(rows) != len(folds) or set(folds) != set(range(10)):
        raise ValueError("Expected one assignment per row and all ten folds")
    for attribute in ("source_id", "group", "fingerprint"):
        owners = {}
        for row, fold in zip(rows, folds):
            key = getattr(row, attribute)
            # Check group integrity even across the eight folds later combined as train.
            owner = fold if attribute == "group" else FOLD_SPLITS[fold]
            if owners.setdefault(key, owner) != owner:
                raise ValueError(f"Cross-partition overlap for {attribute}")


def summarize(rows: list[Comparison], total: int) -> dict:
    counts = Counter(row.target for row in rows)
    return {
        "rows": len(rows),
        "prompt_groups": len({row.group for row in rows}),
        "class_counts": [counts[label] for label in range(3)],
        "class_percentages": [100 * counts[label] / len(rows) for label in range(3)],
        "split_percentage": 100 * len(rows) / total,
    }


def split_dataset(source: Path, destination: Path) -> dict:
    source_checksum = file_hash(source)
    rows = load_comparisons(source)
    folds = assign_folds(rows)
    verify_isolation(rows, folds)
    if source.resolve() in {
        (destination / f"{split}.jsonl.gz").resolve() for split in SPLITS
    } | {(destination / "manifest.json").resolve()}:
        raise ValueError("Input must differ from generated files")
    statistics = {"input": summarize(rows, len(rows))}
    for split in SPLITS:
        statistics[split] = summarize(
            [row for row, fold in zip(rows, folds) if FOLD_SPLITS[fold] == split], len(rows)
        )

    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as staging:
        staged = Path(staging)
        names = {split: f"{split}.jsonl.gz" for split in SPLITS}
        with ExitStack() as stack:
            writers = {}
            for split, name in names.items():
                stream = stack.enter_context((staged / name).open("wb"))
                writers[split] = stack.enter_context(
                    gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0)
                )
            for line, fold in zip(read_lines(source), folds, strict=True):
                writers[FOLD_SPLITS[fold]].write(line)
        if file_hash(source) != source_checksum:
            raise ValueError("Processed source changed during splitting")
        manifest = {
            "algorithm": "StratifiedGroupKFold",
            "n_splits": 10,
            "shuffle": True,
            "random_seed": SEED,
            "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__,
                         "scipy": scipy.__version__},
            "source_sha256": source_checksum,
            "fold_to_split": FOLD_SPLITS,
            "class_mapping": {"A wins": 0, "B wins": 1, "Tie": 2},
            "statistics": statistics,
            "assignments": [
                {"source_id": row.source_id, "group_id": row.group, "fold": fold,
                 "split": FOLD_SPLITS[fold]}
                for row, fold in zip(rows, folds)
            ],
            "output_sha256": {name: file_hash(staged / name) for name in names.values()},
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        for name in (*names.values(), "manifest.json"):
            (staged / name).replace(destination / name)
    return statistics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/comparisons.jsonl.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    args = parser.parse_args()
    print(json.dumps(split_dataset(args.input, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
