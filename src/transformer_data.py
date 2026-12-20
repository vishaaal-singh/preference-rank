"""Aligned, swap-equivariant DeBERTa input preparation."""
from dataclasses import dataclass
import gzip
from itertools import islice
import json
from pathlib import Path

from .conversations import candidate_turns

MODEL_ID = "microsoft/deberta-v3-small"
MODEL_REVISION = "a36c739020e01763fe789b4b85e2df55d6180012"
CLASS_NAMES = {0: "A wins", 1: "B wins", 2: "Tie"}
MAX_LENGTHS = (256, 512)


@dataclass(frozen=True)
class TokenizedComparison:
    turns: tuple
    label: int

    def swapped(self):
        """Analysis-only swap, with the corresponding outcome remapping."""
        return TokenizedComparison(tuple((p, b, a) for p, a, b in self.turns),
                                   (1, 0, 2)[self.label])


@dataclass(frozen=True)
class EncodedComparison:
    input_ids: tuple
    label: int
    original_counts: tuple
    retained_content: tuple
    dropped_turns: int
    full_length: int

    @property
    def retained_counts(self):
        return tuple(sum(len(turn[role]) for turn in self.retained_content) for role in range(3))

    def model_inputs(self):
        return {"input_ids": list(self.input_ids),
                "attention_mask": [1] * len(self.input_ids), "labels": self.label}


def extract_turns(record):
    """Read only the predictive message content and the separate target."""
    features = record["features"]
    a, b = features["candidate_a"], features["candidate_b"]
    if not isinstance(a, list) or not a or len(a) % 2:
        raise ValueError("Expected a nonempty sequence of user/assistant pairs")
    prompt, response_a = candidate_turns(a, len(a) // 2)
    prompt_b, response_b = candidate_turns(b, len(prompt))
    if prompt != prompt_b:
        raise ValueError("Candidate prompts must agree exactly")
    target = record["target"]
    if type(target) is not int or target not in CLASS_NAMES:
        raise ValueError("Expected target 0, 1, or 2")
    return tuple(zip(prompt, response_a, response_b)), target


def response_budgets(a: int, b: int, budget: int) -> tuple[int, int]:
    """Allocate equally; reallocate surplus when either candidate is short."""
    if a + b <= budget:
        return a, b
    half = budget // 2
    if a <= half:
        return a, min(b, budget - a)
    if b <= half:
        return min(a, budget - b), b
    # A lone remaining token never goes preferentially to A or B.
    return half, half


def turn_budgets(lengths: list[int], budget: int) -> list[int]:
    """Water-fill from newest to oldest; every nonempty turn gets a share."""
    allocations = [0] * len(lengths)
    active = [i for i in reversed(range(len(lengths))) if lengths[i]]
    remaining = min(budget, sum(lengths))
    while remaining and active:
        share = remaining // len(active)
        if not share:
            for i in active[:remaining]:
                allocations[i] += 1
            break
        for i in active:
            granted = min(share, lengths[i] - allocations[i])
            allocations[i] += granted
            remaining -= granted
        active = [i for i in active if allocations[i] < lengths[i]]
    return allocations


class BalancedTokenizer:
    """Tokenize each role/turn separately, then serialize aligned triplets."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.headers = tuple(tuple(tokenizer.encode(text, add_special_tokens=False))
                             for text in ("User:", "A:", "B:"))
        self.cut = tuple(tokenizer.encode(" [...]", add_special_tokens=False))
        self.separator = tokenizer.sep_token_id
        self.special_count = tokenizer.num_special_tokens_to_add(pair=False)
        if (self.separator is None or not self.cut or not all(self.headers)
                or len(self.headers[1]) != len(self.headers[2])):
            raise ValueError("Tokenizer must have a separator and equal A/B header costs")
        self.turn_cost = sum(map(len, self.headers)) + 3

    def tokenize_batch(self, records):
        parsed = [extract_turns(record) for record in records]
        texts = [text for turns, _ in parsed for turn in turns for text in turn]
        if not texts:
            return []
        encoded = self.tokenizer(texts, add_special_tokens=False, truncation=False,
                                 return_attention_mask=False, verbose=False)["input_ids"]
        iterator = iter(encoded)
        return [TokenizedComparison(tuple(tuple(tuple(next(iterator)) for _ in range(3))
                                         for _ in turns), label)
                for turns, label in parsed]

    def tokenize(self, record):
        return self.tokenize_batch([record])[0]

    def overhead(self, turns):
        # One [SEP] between role segments; the model adds the final [SEP] and [CLS].
        return self.special_count + turns * self.turn_cost - 1

    def _trim(self, tokens, budget):
        if len(tokens) <= budget:
            return tokens, tokens
        if budget <= len(self.cut) + 1:
            return tokens[:budget], tokens[:budget]
        content_budget = budget - len(self.cut)
        head = (content_budget + 1) // 2
        tail = content_budget - head
        prefix, suffix = tokens[:head], tokens[-tail:]
        return prefix + self.cut + suffix, prefix + suffix

    def encode(self, comparison: TokenizedComparison, max_length: int) -> EncodedComparison:
        if max_length not in MAX_LENGTHS:
            raise ValueError(f"Supported maximum lengths are {MAX_LENGTHS}")
        turns = comparison.turns
        original = tuple(sum(len(turn[role]) for turn in turns) for role in range(3))
        full_length = self.overhead(len(turns)) + sum(original)

        # Reserve complete role triplets and at least one content token per role
        # per retained turn. Only drop oldest whole turns if that cannot fit.
        dropped = 0
        while (full_length > max_length
               and self.overhead(len(turns) - dropped) + 3 * (len(turns) - dropped) > max_length):
            dropped += 1
        selected = turns[dropped:]
        if not selected:
            raise ValueError("No complete conversation turn fits")
        lengths = [[len(turn[role]) for turn in selected] for role in range(3)]
        totals = [sum(role_lengths) for role_lengths in lengths]
        budget = max_length - self.overhead(len(selected))
        if sum(totals) <= budget:
            budgets = totals
        else:
            # Initially reserve one third for the prompt with enough for A and B.
            p = min(totals[0], max(len(selected), budget // 3), budget - 2 * len(selected))
            a, b = response_budgets(totals[1], totals[2], budget - p)
            p = min(totals[0], budget - a - b)
            budgets = [p, a, b]

        per_role = [turn_budgets(role_lengths, amount)
                    for role_lengths, amount in zip(lengths, budgets)]
        retained = []
        body = []
        for index, turn in enumerate(selected):
            kept = []
            for role, ids in enumerate(turn):
                if body:
                    body.append(self.separator)
                body.extend(self.headers[role])
                actual, content = self._trim(ids, per_role[role][index])
                body.extend(actual)
                kept.append(content)
            retained.append(tuple(kept))
        final = tuple(self.tokenizer.build_inputs_with_special_tokens(body))
        if len(final) > max_length:
            raise AssertionError("Computed sequence exceeds configured length")
        return EncodedComparison(final, comparison.label, original, tuple(retained),
                                 dropped, full_length)


def load_tokenizer(checkpoint: Path, *, local_files_only=True):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=local_files_only,
                                         use_fast=False, trust_remote_code=False)


def read_tokenized(source: Path, pipeline: BalancedTokenizer, batch_size=128):
    """Stream only the supplied split, in original row order."""
    with gzip.open(source, "rt", encoding="utf-8") as data:
        while chunk := list(islice(data, batch_size)):
            yield from pipeline.tokenize_batch([json.loads(line) for line in chunk])


def collate_examples(examples, tokenizer):
    """Dynamically pad the provided batch; labels stay separate from input IDs."""
    import torch
    records = [example.model_inputs() for example in examples]
    labels = [record.pop("labels") for record in records]
    batch = tokenizer.pad(records, padding=True, return_tensors="pt")
    batch["labels"] = torch.tensor(labels, dtype=torch.long)
    return batch
