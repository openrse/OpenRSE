"""Check ordered public-validation data and compute tie-aware binary AUC."""

from contextlib import contextmanager

import numpy as np


def validate_score_values(scores):
    if scores.dtype.kind not in "iuf":
        raise ValueError("Prediction scores must be integers or real floating-point values")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite predictions")


def auc(labels, scores):
    validate_score_values(scores)
    if (
        scores.ndim != 1
        or scores.shape != labels.shape
        or not np.isin(labels, [0, 1]).all()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError("Invalid binary validation arrays")
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("AUC requires both classes")
    order = np.argsort(scores, kind="stable")
    _, starts, counts = np.unique(scores[order], return_index=True, return_counts=True)
    average_ranks = starts + (counts + 1) / 2
    rank_sum = average_ranks @ np.add.reduceat(labels[order].astype(float), starts)
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


@contextmanager
def validation_arrays(predictions, truth):
    """Yield the checked prediction and truth archives with their aligned labels."""
    with np.load(predictions, allow_pickle=False) as p, np.load(truth, allow_pickle=False) as t:
        ids = t["ids"]
        if (
            ids.ndim != 1
            or not ids.size
            or not np.array_equal(p["ids"], ids)
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Validation sample identities differ")
        labels = t["labels"]
        if labels.shape != ids.shape:
            raise ValueError("Label coverage differs")
        yield p, t, labels
