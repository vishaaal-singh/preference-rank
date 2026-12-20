import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.preprocessing import (
    SCHEMA, encode_target, format_conversation, normalize_prompt,
    parse_turns, prepare_turns, preprocess,
)


class PreprocessingTests(unittest.TestCase):
    def test_parse_json(self):
        self.assertEqual(parse_turns(r'["a\nb","**Code**"]'), ["a\nb", "**Code**"])
        for bad in ("[]", "{}", '["bad", 5]', "[null]", "[NaN]", "['x']", '["x",]'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_turns(bad)

    def test_null_and_blank(self):
        turns = parse_turns(r'[null, "", " \t", "    print(1)\n"]', allow_null=True)
        self.assertEqual(prepare_turns(turns), [
            "[MISSING_RESPONSE]", "[BLANK_TURN]", "[BLANK_TURN]", "    print(1)\n",
        ])

    def test_multi_turn_formatting(self):
        formatted = format_conversation(["Question?", "More"], ["\n    code", "Answer!"])
        self.assertEqual(formatted, [
            {"role": "user", "content": "Question?"},
            {"role": "assistant", "content": "\n    code"},
            {"role": "user", "content": "More"},
            {"role": "assistant", "content": "Answer!"},
        ])
        with self.assertRaises(ValueError):
            format_conversation(["one", "two"], ["one"])

    def test_labels(self):
        for target in range(3):
            self.assertEqual(encode_target(tuple(str(int(i == target)) for i in range(3))), target)
        for labels in (("0", "0", "0"), ("1", "0", "1"), ("1", "0", "2")):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                encode_target(labels)

    def test_prompt_normalization(self):
        original = ["Cafe\u0301\r\n    A", "  B "]
        self.assertEqual(normalize_prompt(original), ["Café\n    A", "  B "])
        self.assertEqual(original, ["Cafe\u0301\r\n    A", "  B "])
        self.assertNotEqual(normalize_prompt([" A"]), normalize_prompt(["a"]))

    def test_duplicates_conflicts_and_metadata(self):
        comparison = ("m1", "m2", '["p"]', "[null]", '["b"]')
        with TemporaryDirectory() as temp:
            source = Path(temp) / "input.csv"
            destination = Path(temp) / "output.jsonl.gz"
            with source.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(SCHEMA)
                writer.writerows([
                    ("1", *comparison, 1, 0, 0),
                    ("2", *comparison, 1, 0, 0),
                    ("3", *comparison, 0, 1, 0),
                    ("4", *comparison[:-1], '["different"]', 0, 0, 1),
                ])
            stats = preprocess(source, destination)
            with gzip.open(destination, "rt", encoding="utf-8") as file:
                rows = list(map(json.loads, file))
            self.assertEqual([row["target"] for row in rows], [0, 1, 2])
            self.assertEqual([row["audit"]["id"] for row in rows], ["1", "3", "4"])
            self.assertEqual(set(rows[0]["features"]), {"candidate_a", "candidate_b"})
            self.assertEqual(stats["classes"]["duplicates"], [1, 0, 0])
            self.assertEqual(stats["counts"]["conflicting_comparisons"], 1)
            self.assertEqual(stats["counts"]["repeated_prompt_groups"], 1)

    def test_invalid_schema_does_not_replace_output(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "input.csv"
            destination = Path(temp) / "output.jsonl.gz"
            source.write_text("id\n123\n", encoding="utf-8")
            destination.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "Expected columns"):
                preprocess(source, destination)
            self.assertEqual(destination.read_bytes(), b"existing")
