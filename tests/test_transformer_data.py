import os
from pathlib import Path
import unittest

from src.preprocessing import format_conversation
from src.transformer_data import (
    BalancedTokenizer, CLASS_NAMES, collate_examples, extract_turns, load_tokenizer,
    response_budgets, turn_budgets,
)


def example(prompts, a, b, target=0):
    return {"features": {"candidate_a": format_conversation(prompts, a),
                         "candidate_b": format_conversation(prompts, b)},
            "target": target, "audit": {"model_a": "private-model-name", "id": "private-id"}}


class BudgetTests(unittest.TestCase):
    def test_class_mapping_and_alignment(self):
        record = example(["p1", "p2"], ["a1", "a2"], ["b1", "b2"], 2)
        self.assertEqual(extract_turns(record), ((("p1", "a1", "b1"), ("p2", "a2", "b2")), 2))
        self.assertEqual(CLASS_NAMES, {0: "A wins", 1: "B wins", 2: "Tie"})
        with self.assertRaises(ValueError):
            extract_turns(example(["p"], ["a"], ["b"], True))

    def test_equal_and_redistributed_budgets(self):
        self.assertEqual(response_budgets(999, 999, 9), (4, 4))
        self.assertEqual(response_budgets(1, 999, 9), (1, 8))
        self.assertEqual(response_budgets(999, 1, 9), (8, 1))
        self.assertEqual(turn_budgets([100, 1, 100], 8), [3, 1, 4])

    def test_misaligned_prompt_rejected(self):
        record = example(["p"], ["a"], ["b"])
        record["features"]["candidate_b"][0]["content"] = "other"
        with self.assertRaises(ValueError):
            extract_turns(record)


class ActualTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checkpoint = Path(os.environ.get("PREFERENCE_RANK_TOKENIZER", "models/deberta-v3-small"))
        if not checkpoint.is_dir():
            raise RuntimeError("Download the pinned DeBERTa tokenizer before running these tests")
        cls.tokenizer = load_tokenizer(checkpoint)
        cls.pipeline = BalancedTokenizer(cls.tokenizer)

    def test_single_turn_and_metadata_exclusion(self):
        record = example(["Question"], ["Answer"], ["Other answer"], 1)
        first = self.pipeline.encode(self.pipeline.tokenize(record), 256)
        record["audit"] = {"model_a": "changed", "id": "changed"}
        second = self.pipeline.encode(self.pipeline.tokenize(record), 256)
        self.assertEqual(first, second)
        p, a, b = first.retained_content[0]
        self.assertEqual(first.input_ids, tuple(self.tokenizer.build_inputs_with_special_tokens(
            list(self.pipeline.headers[0] + p) + [self.pipeline.separator]
            + list(self.pipeline.headers[1] + a) + [self.pipeline.separator]
            + list(self.pipeline.headers[2] + b))))
        self.assertEqual(first.label, 1)
        self.assertEqual(len(first.input_ids), first.full_length)

    def test_multiturn_and_missing_markers(self):
        record = example(["p1", "p2"], ["[MISSING_RESPONSE]", "answer"],
                         ["first", "[BLANK_TURN]"], 2)
        tokenized = self.pipeline.tokenize(record)
        encoded = self.pipeline.encode(tokenized, 256)
        self.assertEqual(encoded.retained_content, tokenized.turns)
        self.assertEqual(encoded.retained_counts, encoded.original_counts)
        self.assertEqual(len(encoded.input_ids), self.pipeline.overhead(2) + sum(encoded.original_counts))

    def test_length_and_swap_equivariance(self):
        record = example(["prompt " * 500, "second " * 120], ["alpha " * 300, "short"],
                         ["beta " * 900, "response " * 120])
        tokenized = self.pipeline.tokenize(record)
        for limit in (256, 512):
            original = self.pipeline.encode(tokenized, limit)
            swap = self.pipeline.encode(tokenized.swapped(), limit)
            self.assertLessEqual(len(original.input_ids), limit)
            self.assertEqual(len(swap.input_ids), len(original.input_ids))
            self.assertEqual(swap.retained_content, tuple((p, b, a) for p, a, b in original.retained_content))
            self.assertEqual(swap.label, 1)
            self.assertEqual(original, self.pipeline.encode(tokenized, limit))
            self.assertGreater(min(original.retained_counts), 0)

    def test_very_many_turns_remain_aligned(self):
        n = 100
        sample = self.pipeline.tokenize(example(["one"] * n, ["two"] * n, ["three"] * n))
        result = self.pipeline.encode(sample, 256)
        self.assertGreater(result.dropped_turns, 0)
        self.assertEqual(len(result.retained_content) + result.dropped_turns, n)
        self.assertTrue(all(len(turn) == 3 for turn in result.retained_content))
        self.assertLessEqual(len(result.input_ids), 256)

    def test_dynamic_padding_masks_and_labels(self):
        examples = self.pipeline.tokenize_batch([example(["p"], ["a"], ["b"], 0),
                                                  example(["prompt " * 500], ["a " * 300], ["b " * 300], 2)])
        encoded = [self.pipeline.encode(sample, 256) for sample in examples]
        batch = collate_examples(encoded, self.tokenizer)
        self.assertEqual(batch["labels"].tolist(), [0, 2])
        self.assertEqual(batch["input_ids"].shape[1], max(len(e.input_ids) for e in encoded))
        for i, item in enumerate(encoded):
            length = len(item.input_ids)
            self.assertEqual(batch["attention_mask"][i, :length].tolist(), [1] * length)
            self.assertTrue((batch["attention_mask"][i, length:] == 0).all())
            self.assertTrue((batch["input_ids"][i, length:] == self.tokenizer.pad_token_id).all())
