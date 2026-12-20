"""Prepare aligned preference comparisons for later modeling."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata

import pandas as pd

TEXT = ("prompt", "response_a", "response_b")
MODELS = ("model_a", "model_b")
LABELS = ("winner_model_a", "winner_model_b", "winner_tie")
SCHEMA = ("id", *MODELS, *TEXT, *LABELS)


def parse_turns(value: str, *, allow_null: bool = False) -> list:
    """Decode a nonempty array of strings, with response nulls opt-in."""
    turns = json.loads(value)
    if not isinstance(turns, list) or not turns or any(
        not isinstance(turn, str) and not (allow_null and turn is None)
        for turn in turns
    ):
        raise ValueError("Expected a nonempty array of conversation turns")
    return turns


def encode_target(labels: tuple) -> int:
    """Map the active A, B, or tie indicator to 0, 1, or 2."""
    if len(labels) != 3 or any(value not in ("0", "1") for value in labels):
        raise ValueError("Expected three binary target indicators")
    if labels.count("1") != 1:
        raise ValueError("Expected exactly one active target indicator")
    return labels.index("1")


def prepare_turns(turns: list) -> list[str]:
    """Replace null and whitespace-only turns without touching other text."""
    return [
        "[MISSING_RESPONSE]" if turn is None else
        "[BLANK_TURN]" if not turn.strip() else turn
        for turn in turns
    ]


def format_conversation(prompt: list[str], response: list[str]) -> list[dict]:
    """Use structured role tags so text cannot masquerade as a boundary."""
    if len(prompt) != len(response):
        raise ValueError("Prompt and response turn counts differ")
    return [
        {"role": role, "content": content}
        for user_turn, assistant_turn in zip(prompt, response)
        for role, content in (("user", user_turn), ("assistant", assistant_turn))
    ]


def normalize_prompt(prompt: list[str]) -> list[str]:
    """Normalize Unicode and line endings for grouping only."""
    return [
        unicodedata.normalize("NFC", turn.replace("\r\n", "\n").replace("\r", "\n"))
        for turn in prompt
    ]


def comparison_key(row: dict) -> tuple:
    """Compare every raw field except ID, including the original vote."""
    return tuple(row[column] for column in SCHEMA[1:])


def preprocess(source: Path, destination: Path) -> dict:
    """Write gzip JSON Lines and return aggregate diagnostics."""
    if source.resolve() == destination.resolve():
        raise ValueError("Output must differ from input")
    frame = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if set(frame.columns) != set(SCHEMA):
        raise ValueError(f"Expected columns {SCHEMA}; got {tuple(frame.columns)}")

    counts = Counter()
    classes = {key: Counter() for key in ("input", "null", "blank", "duplicates", "output")}
    issues = {column: Counter() for column in TEXT}
    groups = Counter()
    seen = set()
    judgments = {}
    conflicting = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with temp_path.open("wb") as stream, gzip.GzipFile(
            filename="", fileobj=stream, mode="wb", mtime=0
        ) as output:
            for line, values in enumerate(frame.loc[:, list(SCHEMA)].itertuples(index=False, name=None), 2):
                row = dict(zip(SCHEMA, values))
                try:
                    target = encode_target(tuple(row[column] for column in LABELS))
                    turns = {
                        column: parse_turns(row[column], allow_null=column != "prompt")
                        for column in TEXT
                    }
                    if len({len(field) for field in turns.values()}) != 1:
                        raise ValueError("Conversation fields have different turn counts")
                except (ValueError, RecursionError) as error:
                    raise ValueError(f"Record {line - 1} (ID {row['id']}): {error}") from error

                classes["input"][target] += 1
                nulls = {}
                blanks = {}
                for column, field in turns.items():
                    nulls[column] = [i for i, turn in enumerate(field) if turn is None]
                    blanks[column] = [i for i, turn in enumerate(field) if turn is not None and not turn.strip()]
                    for name, positions in (("null", nulls[column]), ("blank", blanks[column])):
                        issues[column][f"{name}_turns"] += len(positions)
                        issues[column][f"{name}_fields"] += bool(positions)
                has_null = any(nulls.values())
                has_blank = any(blanks.values())
                if has_null:
                    classes["null"][target] += 1
                    counts["null_multi_turn"] += len(turns["prompt"]) > 1
                    counts["null_both_responses"] += bool(nulls["response_a"] and nulls["response_b"])
                if has_blank:
                    classes["blank"][target] += 1
                counts["null_and_blank"] += has_null and has_blank

                key = comparison_key(row)
                if key in seen:
                    classes["duplicates"][target] += 1
                    continue
                seen.add(key)
                comparison = key[:-len(LABELS)]
                if judgments.setdefault(comparison, target) != target:
                    conflicting.add(comparison)

                grouping_prompt = normalize_prompt(turns["prompt"])
                groups[tuple(grouping_prompt)] += 1
                prompt, response_a, response_b = (prepare_turns(turns[column]) for column in TEXT)
                record = {
                    "features": {
                        "candidate_a": format_conversation(prompt, response_a),
                        "candidate_b": format_conversation(prompt, response_b),
                    },
                    "target": target,
                    "audit": {
                        "id": row["id"],
                        **{column: row[column] for column in MODELS},
                        "normalized_prompt": grouping_prompt,
                        "null_turn_indices": nulls,
                        "blank_turn_indices": blanks,
                    },
                }
                output.write((json.dumps(record, ensure_ascii=True) + "\n").encode("utf-8"))
                classes["output"][target] += 1
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)

    counts["conflicting_comparisons"] = len(conflicting)
    counts["repeated_prompt_groups"] = sum(size > 1 for size in groups.values())
    counts["rows_in_repeated_prompt_groups"] = sum(size for size in groups.values() if size > 1)
    return {
        "classes": {key: [counter[i] for i in range(3)] for key, counter in classes.items()},
        "turn_issues": issues,
        "counts": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/comparisons.jsonl.gz"))
    args = parser.parse_args()
    print(json.dumps(preprocess(args.input, args.output), indent=2))


if __name__ == "__main__":
    main()
