"""Score IntSR's two 100-candidate tasks with equal group weights."""

import numpy as np

from openrse.tasks.autorse.scores import validate_score_values, validation_arrays


def score(predictions, truth):
    with validation_arrays(predictions, truth) as (p, t, labels):
        scores, candidates, groups = p["scores"], t["candidates"], t["groups"]
        validate_score_values(scores)
        if (
            scores.shape != (len(labels), 100)
            or candidates.shape != scores.shape
            or not np.array_equal(candidates, p["candidates"])
        ):
            raise ValueError("IntSR candidate identities or order differ")
        if (
            groups.shape != labels.shape
            or not np.array_equal(groups, p["groups"])
            or not np.array_equal(candidates[:, 0], labels)
        ):
            raise ValueError("IntSR groups or positive items differ")
        # Upstream validation averages DCG across every possible rank inside a tie.
        greater = (scores > scores[:, :1]).sum(1)
        tied = (scores == scores[:, :1]).sum(1)
        discounts = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 12)))]
        values = (
            discounts[np.minimum(greater + tied, 10)] - discounts[np.minimum(greater, 10)]
        ) / tied
        if set(np.unique(groups)) != {0, 1}:
            raise ValueError("Missing IntSR scenario")
        rec, search = (float(values[groups == i].mean()) for i in range(2))
        return {
            "rec_ndcg_at_10": rec,
            "search_ndcg_at_10": search,
            "macro_ndcg_at_10": (rec + search) / 2,
        }
