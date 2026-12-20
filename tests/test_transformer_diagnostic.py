import unittest
from types import SimpleNamespace

import torch

from src.transformer_diagnostic import parameter_changes, sample_training


class DiagnosticTests(unittest.TestCase):
    def test_unique_balanced_nonconflicting_reproducible_sample(self):
        rows = [(i, SimpleNamespace(input_ids=(i,), label=i % 3)) for i in range(150)]
        rows.extend([(150, SimpleNamespace(input_ids=(0,), label=1)),
                     (151, SimpleNamespace(input_ids=(1,), label=1))])
        selected = sample_training(rows, 42, 128)
        self.assertEqual([x[0] for x in selected], [x[0] for x in sample_training(rows, 42, 128)])
        self.assertEqual(len({x[1].input_ids for x in selected}), 128)
        self.assertNotIn((0,), {x[1].input_ids for x in selected})
        self.assertEqual([sum(x[1].label == k for x in selected) for k in range(3)], [43, 43, 42])

    def test_relative_change_and_finite_validation(self):
        result = parameter_changes({"x": torch.tensor([3., 4.])}, {"x": torch.tensor([6., 8.])})
        self.assertAlmostEqual(result["x"]["relative_change"], 1)
        with self.assertRaises(AssertionError):
            parameter_changes({"x": torch.zeros(1)}, {"x": torch.tensor([float("nan")])})
