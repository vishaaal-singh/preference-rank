import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from src.evaluate import evaluate, predict_ordered, validate_probabilities
from src.features import (
    TURN_SEPARATOR, extract_documents, fit_vectorizer, numeric_matrix,
    response_lengths, text_matrix, vectorize,
)
from src.preprocessing import format_conversation


class FeatureTests(unittest.TestCase):
    def setUp(self):
        prompt = ["Original prompt", "Second turn"]
        self.record = {
            "features": {
                "candidate_a": format_conversation(prompt, ["one two", "[MISSING_RESPONSE]"]),
                "candidate_b": format_conversation(prompt, ["[BLANK_TURN]", "[MISSING_RESPONSE]"]),
            },
            "target": 2,
            "audit": {"id": "hidden", "model_a": "hidden", "null_turn_indices": {"response_a": [1]},
                      "blank_turn_indices": {"response_b": [0]}},
        }

    def test_document_extraction(self):
        prompt, a, b = extract_documents(self.record)
        self.assertEqual(prompt, TURN_SEPARATOR.join(["Original prompt", "Second turn"]))
        self.assertEqual(a, TURN_SEPARATOR.join(["one two", "[MISSING_RESPONSE]"]))
        self.assertNotIn("hidden", b)

    def test_length_skips_only_inserted_markers(self):
        self.assertEqual(response_lengths(self.record), (2, 1, 2))
        self.record["audit"]["null_turn_indices"]["response_b"] = [1]
        self.assertEqual(response_lengths(self.record), (2, 0, 2))

    def test_training_only_vocabulary_and_sparse_layout(self):
        documents = [("Shared x", "Shared response", "Other response")] * 3
        vectorizer = fit_vectorizer(documents)
        vocabulary = vectorizer.vocabulary_.copy()
        p, a, b = vectorize(vectorizer, [("Shared heldout", "Shared", "Other")])
        column = vocabulary["Shared"]
        self.assertGreater(p[0, column], 0)
        self.assertGreater(a[0, column], 0)
        self.assertEqual(b[0, column], 0)
        self.assertNotIn("heldout", vectorizer.vocabulary_)
        self.assertNotIn("x", vocabulary)
        self.assertEqual(vocabulary, vectorizer.vocabulary_)
        matrix = text_matrix(p, a, b)
        self.assertTrue(sparse.isspmatrix_csr(matrix))
        self.assertEqual(matrix.shape, (1, 4 * len(vocabulary)))
        self.assertEqual((matrix[:, 3 * len(vocabulary):] != a - b).nnz, 0)

    def test_numeric_features_zero_length_and_cosines(self):
        a = sparse.csr_matrix([[1.0, 0.0]])
        b = sparse.csr_matrix((1, 2))
        result = numeric_matrix(a, a, b, [(2, 0, 2)])
        np.testing.assert_allclose(result[0], [math.log(3), 0, math.log(3), 1, 0, 1, 0, 2])


class EvaluationTests(unittest.TestCase):
    def test_probability_validation(self):
        for invalid in ([[0.1, 0.1, 0.1]], [[0.2, -0.1, 0.9]], [[np.nan, 0, 1]], [[0.2, 0.8]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_probabilities(invalid)

    def test_class_order(self):
        class Classifier:
            classes_ = [2, 0, 1]

            def predict_proba(self, features):
                return np.array([[0.2, 0.5, 0.3]])

        np.testing.assert_allclose(predict_ordered(Classifier(), None), [[0.5, 0.3, 0.2]])

    def test_metrics_uniform_baseline(self):
        metrics = evaluate([0, 1, 2], np.full((3, 3), 1 / 3))
        self.assertAlmostEqual(metrics["log_loss"], math.log(3))
        self.assertAlmostEqual(metrics["accuracy"], 1 / 3)
        self.assertAlmostEqual(metrics["macro_f1"], 1 / 6)
        self.assertEqual(metrics["confusion"], [[1, 0, 0], [1, 0, 0], [1, 0, 0]])

    def test_serialization_reload(self):
        documents = [("prompt", "alpha", "beta"), ("prompt", "beta", "alpha"),
                     ("prompt", "equal", "equal")] * 3
        vectorizer = fit_vectorizer(documents)
        features = text_matrix(*vectorize(vectorizer, documents))
        model = LogisticRegression().fit(features, [0, 1, 2] * 3)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.joblib"
            joblib.dump((vectorizer, model), path)
            loaded_vectorizer, loaded_model = joblib.load(path)
            restored = text_matrix(*vectorize(loaded_vectorizer, documents))
            np.testing.assert_allclose(predict_ordered(loaded_model, restored),
                                       predict_ordered(model, features), atol=1e-12)
