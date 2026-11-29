"""Label-independent candidate ranking for the Goodreads sampled protocol."""
from __future__ import annotations

import numpy as np


def candidate_matrix(ev):
    lengths = np.diff(ev["indptr"])
    width = int(lengths.max()) if len(lengths) else 0
    items = np.zeros((len(lengths), width), dtype=np.int32)
    valid = np.arange(width)[None, :] < lengths[:, None]
    items[valid] = ev["items"]
    return items, valid


def sampled_metrics(scores, ev):
    """Sort all candidates first; consult held-out labels only for metrics.

    Scores must follow candidate_matrix(ev). Ties use item ID, never the target.
    The existing build_eval layout places observed lows immediately before the
    target; random unobserved candidates are not treated as known dislikes.
    """
    k = 10
    items, valid = candidate_matrix(ev)
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != items.shape or not len(items):
        raise ValueError("scores must match a nonempty sampled evaluation set")
    if not np.isfinite(values[valid]).all():
        raise ValueError("candidate scores must be finite")
    values = np.where(valid, values, -np.inf)
    order = np.lexsort((items, -values), axis=1)[:, :k]
    available = np.take_along_axis(valid, order, axis=1)
    top = np.where(available, np.take_along_axis(items, order, axis=1), -1)
    hits = (top == ev["test_items"][:, None]) & available
    discount = 1 / np.log2(np.arange(2, hits.shape[1] + 2))
    lengths = np.diff(ev["indptr"])
    columns = np.arange(items.shape[1])[None, :]
    low_mask = ((columns >= (lengths - 1 - ev["neg_len"])[:, None])
                & (columns < (lengths - 1)[:, None]) & valid)
    low_hits = (np.take_along_axis(low_mask, order, axis=1) & available).sum(axis=1)
    per_user = {"ndcg@10": (hits * discount).sum(axis=1),
                "recall@10": hits.any(axis=1).astype(float),
                "observed-low-hit@10": low_hits / k}
    summary = {key: float(value.mean()) for key, value in per_user.items()}
    has_low = ev["neg_len"] > 0
    summary.update({"users": len(items), "users_with_observed_low": int(has_low.sum()),
                    "observed_low_hits": int(low_hits.sum()),
                    "observed_low_targets": int(ev["neg_len"].sum()),
                    "observed-low-hit@10|has-low": (
                        float((low_hits[has_low] / k).mean()) if has_low.any() else None),
                    "coverage@10": float(len(np.unique(top[top >= 0])) / len(ev["pool"]))})
    return summary, per_user, top
