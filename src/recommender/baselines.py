"""基线与模型：热门推荐、ItemCF。"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags

from .data import n_items, n_users


class Popularity:
    name = "popularity"

    def __init__(self, data):
        tr = data["train"]
        self.counts = np.bincount(tr["item"], minlength=n_items(data)).astype(np.float64)

    def score(self, user: int, candidates: np.ndarray) -> np.ndarray:
        return self.counts[candidates]


class ItemCF:
    """只用正反馈的 item-based CF，余弦相似度，分数为与用户正反馈项相似度之和。"""

    name = "itemcf"

    def __init__(self, data, min_rating: float = 4.0, name: str | None = None):
        tr = data["train"]
        n_user, n_item = n_users(data), n_items(data)
        if name:
            self.name = name
        keep = tr["rating"] >= min_rating
        rows = tr["user"][keep]
        cols = tr["item"][keep]
        self.matrix = csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_user, n_item)
        ).tocsr()
        norms = np.sqrt(np.asarray(self.matrix.sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        self.normalized = (self.matrix @ diags(1.0 / norms)).tocsr()
        self.by_item = self.normalized.T.tocsr()

    def score(self, user: int, candidates: np.ndarray) -> np.ndarray:
        """score(u, x) = Σ_{i∈正反馈(u)} cosine(i, x)。

        先把用户正反馈商品的用户向量加起来得到 w（长度 = 用户数），
        再让候选商品的用户向量与 w 做内积。
        """
        start, end = self.matrix.indptr[user], self.matrix.indptr[user + 1]
        positives = self.matrix.indices[start:end]
        if len(positives) == 0:
            return np.zeros(len(candidates))
        weights = np.asarray(self.by_item[positives].sum(axis=0)).ravel()
        return np.asarray(self.by_item[candidates] @ weights).ravel()
