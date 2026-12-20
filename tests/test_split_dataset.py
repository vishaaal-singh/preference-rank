import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.preprocessing import format_conversation
from src.split_dataset import (
    FOLD_SPLITS, assign_folds, comparison_fingerprint, file_hash,
    split_dataset, validate_record, verify_isolation,
)


def sample(group, target, source_id, *, swap=False):
    prompt = [f"Prompt {group}"]
    a, b = ["Response A"], ["Response B"]
    if swap:
        a, b = b, a
    return {
        "features": {
            "candidate_a": format_conversation(prompt, a),
            "candidate_b": format_conversation(prompt, b),
        },
        "target": target,
        "audit": {"id": str(source_id), "normalized_prompt": prompt},
    }


class SplitDatasetTests(unittest.TestCase):
    def setUp(self):
        self.records = [sample(group, target, group * 3 + target)
                        for group in range(20) for target in range(3)]
        self.rows = list(map(validate_record, self.records))

    def test_group_isolation(self):
        folds = assign_folds(self.rows)
        verify_isolation(self.rows, folds)
        for index in range(0, len(folds), 3):
            self.assertEqual(len(set(folds[index:index + 3])), 1)

    def test_determinism_and_completeness(self):
        folds = assign_folds(self.rows)
        self.assertEqual(folds, assign_folds(self.rows))
        self.assertEqual(len(folds), len(self.rows))
        self.assertEqual(set(folds), set(range(10)))
        with self.assertRaises(ValueError):
            verify_isolation(self.rows, folds[:-1])

    def test_swapped_fingerprint_and_leakage_guard(self):
        original = self.rows[0]
        swapped = validate_record(sample(0, 1, "swapped", swap=True))
        self.assertEqual(original.fingerprint, swapped.fingerprint)
        self.assertNotEqual(comparison_fingerprint(["p"], ["a", "b"], ["c", "d"]),
                            comparison_fingerprint(["p"], ["b", "a"], ["c", "d"]))
        # Give the swapped row a different group to exercise the independent guard.
        rows = [*self.rows, swapped._replace(group="other")]
        folds = assign_folds(self.rows)
        other_fold = 9 if FOLD_SPLITS[folds[0]] != "test" else 8
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            verify_isolation(rows, [*folds, other_fold])

    def test_file_round_trip_preserves_votes_and_assignments(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl.gz"
            with gzip.open(source, "wt", encoding="utf-8") as output:
                for record in self.records:
                    output.write(json.dumps(record) + "\n")
            destination = root / "splits"
            split_dataset(source, destination)
            manifest_path = destination / "manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            expected = {r["audit"]["id"]: r for r in self.records}
            assignments = {r["source_id"]: r["split"] for r in manifest["assignments"]}
            self.assertEqual(manifest["source_sha256"], file_hash(source))
            for name, checksum in manifest["output_sha256"].items():
                path = destination / name
                self.assertEqual(checksum, file_hash(path))
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    for line in stream:
                        record = json.loads(line)
                        source_id = record["audit"]["id"]
                        self.assertEqual(assignments[source_id], name.split(".")[0])
                        self.assertEqual(record, expected.pop(source_id))
            self.assertFalse(expected)
            before = manifest_path.read_bytes()
            split_dataset(source, destination)
            self.assertEqual(before, manifest_path.read_bytes())

    def test_invalid_labels_and_source_overlap(self):
        row = sample(0, True, "bad")
        with self.assertRaisesRegex(ValueError, "Target"):
            validate_record(row)
        folds = assign_folds(self.rows)
        other_fold = 9 if FOLD_SPLITS[folds[0]] != "test" else 8
        with self.assertRaisesRegex(ValueError, "source_id"):
            verify_isolation([*self.rows, self.rows[0]], [*folds, other_fold])
