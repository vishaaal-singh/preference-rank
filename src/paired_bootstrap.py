"""Paired prompt-group bootstrap on development loss differences."""
import json
import numpy as np

def prompt_group_key(normalized_prompt):
    """Serialize the existing normalized conversation prompt without flattening turns."""
    return json.dumps(normalized_prompt, ensure_ascii=False, separators=(",",":"))


def paired_group_bootstrap(differences, groups, replicates=2000, seed=271828):
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or len(differences) != len(groups) or not np.isfinite(differences).all():
        raise ValueError("Expected one finite paired difference per group-labelled observation")
    _, codes = np.unique(groups, return_inverse=True)
    counts = np.bincount(codes)
    sums = np.bincount(codes, weights=differences)
    rng = np.random.default_rng(seed)
    statistics = []
    for _ in range(replicates):
        sampled = rng.integers(0, len(counts), size=len(counts))
        statistics.append(sums[sampled].sum() / counts[sampled].sum())
    lo, hi = np.quantile(statistics, [.025,.975])
    return {"difference": float(differences.mean()), "ci95": [float(lo),float(hi)],
            "replicates": replicates, "seed": seed, "groups": len(counts)}

