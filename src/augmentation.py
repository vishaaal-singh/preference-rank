"""Response-swap transformations and independent per-exposure decisions."""
from copy import deepcopy
import gzip
import hashlib
from itertools import islice
import json

import numpy as np

from .transformer_data import extract_turns

SWAP = (1, 0, 2)


def swap_record(record):
    """Swap complete histories and candidate-specific audit fields without mutation."""
    extract_turns(record)
    result = deepcopy(record)
    features = result["features"]
    features["candidate_a"], features["candidate_b"] = features["candidate_b"], features["candidate_a"]
    result["target"] = SWAP[result["target"]]
    audit = result.get("audit", {})
    missing = object()
    for mapping, left, right in [(audit, "model_a", "model_b"),
                                 *((audit[k], "response_a", "response_b")
                                   for k in ("null_turn_indices", "blank_turn_indices") if k in audit)]:
        if left in mapping or right in mapping:
            a, b = mapping.pop(left, missing), mapping.pop(right, missing)
            if b is not missing:
                mapping[left] = b
            if a is not missing:
                mapping[right] = a
    return result


def swap_decisions(size, epochs, seed, probability=.5):
    """One independent decision per original row per epoch; no global RNG mutation."""
    if not 0 <= probability <= 1:
        raise ValueError("Invalid probability")
    return np.random.default_rng(seed).random((epochs, size)) < probability


def load_swapped_cache(source, expected, pipeline, config, directory, original):
    """Use the same balanced encoder on swapped tokenized histories, cache privately."""
    import torch
    from .stage_deberta import digest
    if digest(source) != expected:
        raise ValueError("Split checksum mismatch")
    key = hashlib.sha256(json.dumps([expected, config["format_sha256"], config["max_length"],
                                    "swap_before_encode_v1"]).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("swapped-" + key + ".pt")
    if path.exists():
        records = torch.load(path, map_location="cpu", weights_only=False)
    else:
        records = []
        with gzip.open(source, "rt", encoding="utf-8") as stream:
            while lines := list(islice(stream, 128)):
                rows = [json.loads(line) for line in lines]
                for row, tokenized in zip(rows, pipeline.tokenize_batch(rows)):
                    records.append((row["audit"]["id"], pipeline.encode(tokenized.swapped(), config["max_length"])))
        temporary = path.with_suffix(".tmp")
        torch.save(records, temporary)
        temporary.replace(path)
    assert len(records) == len(original)
    for (identifier, swapped), (original_id, normal) in zip(records, original):
        assert identifier == original_id and swapped.label == SWAP[normal.label]
        assert swapped.retained_content == tuple((p, b, a) for p, a, b in normal.retained_content)
        assert len(swapped.input_ids) == len(normal.input_ids)
    return records


