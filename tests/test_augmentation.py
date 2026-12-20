import unittest
from pathlib import Path

import numpy as np

from src.augmentation import swap_decisions, swap_record
from src.preprocessing import format_conversation
from src.symmetric_inference import map_swapped, symmetric_probabilities, symmetric_inference
from src.transformer_data import BalancedTokenizer, extract_turns, load_tokenizer
from src.train_transformer_two_epoch import epoch_orders


def example(target=0):
    return {"target": target, "features": {
        "candidate_a": format_conversation(["p", "next"], ["[MISSING_RESPONSE]", "long " * 600]),
        "candidate_b": format_conversation(["p", "next"], ["short", "[BLANK_RESPONSE]"])},
        "audit": {"id": "private", "model_a": None, "model_b": "private", "normalized_prompt": "p",
                  "null_turn_indices": {"prompt": [], "response_a": [0], "response_b": []},
                  "blank_turn_indices": {"prompt": [], "response_a": [], "response_b": [1]}}}


class SwapTests(unittest.TestCase):
    def test_swapping_labels_and_complete_histories(self):
        for label, mapped in enumerate((1, 0, 2)):
            original = example(label)
            swapped = swap_record(original)
            self.assertEqual(swapped["target"], mapped)
            self.assertEqual(swapped["features"]["candidate_a"], original["features"]["candidate_b"])
            self.assertEqual(swapped["audit"]["null_turn_indices"]["response_b"], [0])
            self.assertEqual(swapped["audit"]["blank_turn_indices"]["response_a"], [1])
            self.assertEqual(extract_turns(swapped)[0], tuple((p,b,a) for p,a,b in extract_turns(original)[0]))
            self.assertEqual(swap_record(swapped), original)

    def test_determinism_and_order_independence(self):
        before = epoch_orders(45977, 42, 2)
        mask = swap_decisions(45977, 2, 20261219)
        np.testing.assert_array_equal(mask, swap_decisions(45977, 2, 20261219))
        self.assertFalse(np.array_equal(mask[0], mask[1]))
        self.assertEqual(before, epoch_orders(45977, 42, 2))
        self.assertTrue(.49 < mask.mean() < .51)

    def test_actual_tokenization_equivariance(self):
        pipeline = BalancedTokenizer(load_tokenizer(Path("models/deberta-v3-small")))
        original = example()
        tokenized = pipeline.tokenize(original)
        self.assertEqual(pipeline.tokenize(swap_record(original)), tokenized.swapped())
        for length in (256,512):
            a = pipeline.encode(tokenized, length)
            b = pipeline.encode(tokenized.swapped(), length)
            self.assertEqual(b.retained_content, tuple((p,y,x) for p,x,y in a.retained_content))
            self.assertEqual(a.label, 0)
            self.assertEqual(b.label, 1)
            self.assertEqual(set(a.model_inputs()), {"input_ids","attention_mask","labels"})
            self.assertEqual(pipeline.encode(pipeline.tokenize(original), length), a)


class SymmetricTests(unittest.TestCase):
    def test_example_and_equivariance(self):
        p, q = np.array([.6,.25,.15]), np.array([.35,.5,.15])
        result = symmetric_probabilities(p,q)
        np.testing.assert_allclose(result, [.55,.30,.15])
        np.testing.assert_allclose(result, map_swapped(symmetric_probabilities(q,p)))
        np.testing.assert_allclose(symmetric_probabilities(p,p), [.425,.425,.15])
        np.testing.assert_allclose(symmetric_inference(lambda x:x, p, q), result)

    def test_batch_and_validation(self):
        p = np.array([[.6,.25,.15],[.25,.25,.5]])
        q = np.array([[.35,.5,.15],[.4,.4,.2]])
        np.testing.assert_allclose(symmetric_probabilities(p,q), [symmetric_probabilities(a,b) for a,b in zip(p,q)])
        with self.assertRaises(ValueError):
            symmetric_probabilities([np.nan,0,1],q[0])
        with self.assertRaises(ValueError):
            symmetric_probabilities([-.1,.1,1],q[0])
