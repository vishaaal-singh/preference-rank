"""Training-only, shared TF-IDF and sparse comparison features."""
from itertools import chain

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

TURN_SEPARATOR = "\n preferencerankturnboundary \n"


def extract_documents(record):
    """Return the ordered prompt, A response, and B response documents."""
    a, b = (record["features"][f"candidate_{side}"] for side in ("a", "b"))
    return tuple(TURN_SEPARATOR.join(message["content"] for message in messages)
                 for messages in (a[::2], a[1::2], b[1::2]))


def response_lengths(record):
    """Count original assistant words, skipping inserted markers by turn index."""
    lengths = []
    for side in ("a", "b"):
        column = f"response_{side}"
        audit = record.get("audit", {})
        skipped = set(audit.get("null_turn_indices", {}).get(column, ()))
        skipped.update(audit.get("blank_turn_indices", {}).get(column, ()))
        turns = record["features"][f"candidate_{side}"][1::2]
        lengths.append(sum(len(turn["content"].split()) for i, turn in enumerate(turns)
                           if i not in skipped))
    return (*lengths, len(turns))


def fit_vectorizer(training_documents):
    return TfidfVectorizer(
        ngram_range=(1, 2), max_features=20_000, min_df=3,
        sublinear_tf=True, lowercase=False, norm="l2",
    ).fit(chain.from_iterable(training_documents))


def vectorize(vectorizer, documents):
    return tuple(vectorizer.transform(column) for column in zip(*documents))


def text_matrix(prompt, a, b):
    return sparse.hstack((prompt, a, b, a - b), format="csr")


def numeric_matrix(prompt, a, b, lengths):
    """L2-normalized TF-IDF dot products are cosine similarities."""
    def cosine(left, right):
        return np.asarray(left.multiply(right).sum(axis=1)).ravel()

    words_a, words_b, turns = np.asarray(lengths).T
    log_a, log_b = np.log1p(words_a), np.log1p(words_b)
    pa, pb = cosine(prompt, a), cosine(prompt, b)
    return np.column_stack((log_a, log_b, log_a - log_b, pa, pb, pa - pb,
                            cosine(a, b), turns))
