"""Probability-level response-swap symmetrization."""
import numpy as np


def validate_probabilities(values):
    p = np.asarray(values, dtype=np.float64)
    if p.shape[-1:] != (3,) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Expected finite, nonnegative A/B/tie probabilities")
    if not np.allclose(p.sum(axis=-1), 1, atol=1e-6, rtol=0):
        raise ValueError("Probabilities must sum to one")
    return p


def map_swapped(values):
    return validate_probabilities(values)[..., [1, 0, 2]]


def symmetric_probabilities(original, swapped):
    p, q = validate_probabilities(original), map_swapped(swapped)
    if p.shape != q.shape:
        raise ValueError("Paired shapes must match")
    return validate_probabilities((p + q) / 2)


def symmetric_inference(predict, original, swapped):
    """Predict each orientation in inference mode in the caller, then average."""
    return symmetric_probabilities(predict(original), predict(swapped))
