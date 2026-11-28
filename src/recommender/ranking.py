"""Full-catalog evaluation with held-out multi-positive relevance and no answer injection."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .goodreads import n_items, n_users


def interactions(data, rating_min=0, rating_max=5):
    tr = data["train"]
    keep = (tr["rating"] >= rating_min) & (tr["rating"] <= rating_max)
    return csr_matrix((np.ones(keep.sum(), np.float32),
                       (tr["user"][keep], tr["item"][keep])),
                      shape=(n_users(data), n_items(data)))


def catalog_eval(data, split, cap=None, seed=2026):
    if split not in ("valid", "test"):
        raise ValueError("split must be valid or test")
    nu, ni = n_users(data), n_items(data)
    train = interactions(data)
    seen = train
    if split == "test":
        va = data["valid"]
        seen = seen + csr_matrix((np.ones(len(va["user"])), (va["user"], va["item"])), shape=(nu, ni))
    seen = seen.astype(bool).tocsr()
    target = data[split]
    labels = []
    for low, high in ((4, 5), (1, 2)):
        keep = (target["rating"] >= low) & (target["rating"] <= high)
        mat = csr_matrix((np.ones(keep.sum()), (target["user"][keep], target["item"][keep])), shape=(nu, ni))
        mat = mat - mat.multiply(seen)
        mat.eliminate_zeros()
        labels.append(mat.astype(bool).tocsr())
    relevant, negative = labels
    users = np.flatnonzero((relevant.getnnz(axis=1) > 0) & (train.getnnz(axis=1) > 0))
    if cap and len(users) > cap:
        users = np.sort(np.random.default_rng(seed).choice(users, cap, replace=False))
    return {"users": users, "seen": seen[users], "positive": relevant[users],
            "negative": negative[users], "pool": np.flatnonzero(train.getnnz(axis=0)),
            "split": split, "n_items": ni}


def top_catalog(scores, ev, k=200, device="cpu"):
    """Mask before retrieval. Stable ties follow ascending item ID."""
    if device == "cuda":
        import torch
        values = torch.as_tensor(scores, device=device).clone()
        allowed = torch.zeros(values.shape[1], dtype=torch.bool, device=device)
        allowed[ev["pool"]] = True
        values[:, ~allowed] = -torch.inf
        rows, cols = ev["seen"].nonzero()
        values[rows, cols] = -torch.inf
        indices = torch.argsort(values, dim=1, descending=True, stable=True)[:, :k]
        indices = indices.masked_fill(~torch.isfinite(values.gather(1, indices)), -1)
        return indices.cpu().numpy().astype(np.int32)
    scores = np.asarray(scores).copy()
    allowed = np.zeros(scores.shape[1], dtype=bool)
    allowed[ev["pool"]] = True
    scores[:, ~allowed] = -np.inf
    rows, cols = ev["seen"].nonzero()
    scores[rows, cols] = -np.inf
    # argpartition plus deterministic tie handling on the selected boundary.
    k = min(k, scores.shape[1])
    cut = np.partition(scores, -k, axis=1)[:, -k]
    result = np.full((len(scores), k), -1, dtype=np.int32)
    for row, threshold in enumerate(cut):
        above = np.flatnonzero(scores[row] > threshold)
        ties = np.flatnonzero((scores[row] == threshold) & np.isfinite(scores[row]))
        ids = np.concatenate((above, ties[:max(0, k - len(above))]))
        ids = ids[np.lexsort((ids, -scores[row, ids]))][:k]
        result[row, :len(ids)] = ids
    return result


def ranking_metrics(top, ev):
    n = len(top)
    safe = np.maximum(top, 0)
    rows = np.repeat(np.arange(n), top.shape[1])
    hits = np.asarray(ev["positive"][rows, safe.ravel()]).reshape(top.shape) * (top >= 0)
    lows = np.asarray(ev["negative"][rows, safe.ravel()]).reshape(top.shape) * (top >= 0)
    total = ev["positive"].getnnz(axis=1)
    per_user = {}
    for k in (10, 20, 200):
        if top.shape[1] < k:
            continue
        per_user[f"recall@{k}"] = hits[:, :k].sum(axis=1) / total
        if k <= 20:
            discounts = 1 / np.log2(np.arange(2, k + 2))
            ideal = np.cumsum(discounts)[np.minimum(total, k) - 1]
            per_user[f"ndcg@{k}"] = (hits[:, :k] * discounts).sum(axis=1) / ideal
    per_user["observed-low-hit@10"] = lows[:, :10].sum(axis=1) / 10
    summary = {key: float(values.mean()) for key, values in per_user.items()}
    summary["coverage@10"] = float(len(np.unique(top[:, :10][top[:, :10] >= 0])) / len(ev["pool"]))
    summary["users"] = n
    return summary, per_user


def paired_bootstrap(a, b, seed=2026, draws=2000):
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(draws)])
    return {"delta": float(diff.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}
