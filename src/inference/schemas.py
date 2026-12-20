"""Validated request and structured, JSON-serializable prediction result."""
from dataclasses import asdict, dataclass
from typing import Optional
from collections.abc import Sequence
import math

import numpy as np

from ..preprocessing import format_conversation, prepare_turns
from ..symmetric_inference import validate_probabilities

MAX_TURNS = 128
MAX_CHARACTERS = 100_000
CLASS_ORDER = ("A wins", "B wins", "Tie")


def turns(value, name, allow_null=False):
    if isinstance(value, str) or (value is None and allow_null):
        value = [value]
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be text or a nonempty list of turns")
    if len(value) > MAX_TURNS:
        raise ValueError(f"At most {MAX_TURNS} turns are supported")
    if any(not isinstance(item, str) and not (allow_null and item is None) for item in value):
        raise ValueError(f"{name} contains an invalid turn")
    return tuple(value)


@dataclass(frozen=True)
class PredictionRequest:
    prompt: str | list[str]
    response_a: str | list[str | None] | None
    response_b: str | list[str | None] | None

    def record(self):
        p = turns(self.prompt, "prompt")
        a = turns(self.response_a, "response_a", True)
        b = turns(self.response_b, "response_b", True)
        if len(p) != len(a) or len(p) != len(b):
            raise ValueError("Prompt and response turn counts must match")
        if not any(t.strip() for t in p):
            raise ValueError("At least one prompt turn must contain text")
        fields = dict(zip(("prompt", "response_a", "response_b"), (p, a, b)))
        if sum(len(t) for values in fields.values() for t in values if t is not None) > MAX_CHARACTERS:
            raise ValueError(f"At most {MAX_CHARACTERS} total characters are supported")
        nulls = {k: [i for i,t in enumerate(v) if t is None] for k,v in fields.items()}
        blanks = {k: [i for i,t in enumerate(v) if t is not None and not t.strip()] for k,v in fields.items()}
        p,a,b = (prepare_turns(list(v)) for v in fields.values())
        # Structural target required by the frozen formatter, excluded from model input.
        return {"features": {"candidate_a": format_conversation(p,a), "candidate_b": format_conversation(p,b)},
                "target": 2, "audit": {"null_turn_indices": nulls, "blank_turn_indices": blanks}}


def preference(probabilities):
    p=validate_probabilities(probabilities)
    maxima=tuple(CLASS_ORDER[i] for i in range(3) if p[i]==p.max())
    if len(maxima)==1:
        return maxima[0], maxima
    return ("A/B ambiguous" if {"A wins","B wins"}.issubset(maxima) else "Ambiguous maximum"), maxima


@dataclass(frozen=True)
class PredictionResult:
    configuration: str
    probabilities: tuple[float,float,float]
    predicted_preference: str
    maximal_classes: tuple[str,...]
    maximum_probability: float
    predictive_entropy: float
    calibrated: bool
    temperature: float | None
    symmetric: bool
    raw_original_probabilities: tuple[float,float,float] | None
    raw_remapped_swapped_probabilities: tuple[float,float,float] | None
    raw_order_discrepancy: float | None
    final_order_discrepancy: float | None
    truncation: dict | None
    latency_ms: float
    device: str

    def to_dict(self):
        return asdict(self)
