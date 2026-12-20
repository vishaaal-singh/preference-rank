"""Fixed-class probability validation and development metrics."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.metrics import precision_recall_fscore_support

CLASSES = (0, 1, 2)
NAMES = ("A wins", "B wins", "Tie")


def validate_probabilities(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    if (probabilities.ndim != 2 or probabilities.shape[1] != len(CLASSES)
            or not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-8)):
        raise ValueError("Expected finite, nonnegative probability rows with three columns summing to one")
    return probabilities


def predict_ordered(model, features):
    classes = list(model.classes_)
    if sorted(classes) != list(CLASSES):
        raise ValueError("Classifier does not have the expected classes")
    return validate_probabilities(model.predict_proba(features)[:, [classes.index(k) for k in CLASSES]])


def evaluate(labels, probabilities):
    probabilities = validate_probabilities(probabilities)
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=CLASSES, zero_division=0
    )
    return {
        "log_loss": float(log_loss(labels, probabilities, labels=CLASSES)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1.mean()),
        "confusion": confusion_matrix(labels, predicted, labels=CLASSES).tolist(),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for name, p, r, f, n in zip(NAMES, precision, recall, f1, support)
        },
    }
